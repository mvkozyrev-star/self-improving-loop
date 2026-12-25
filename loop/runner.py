"""Keeps the loop going by itself.

Before every round the runner:
  1. asks the desk for newer code (GET /api/code, LOOP_TOKEN side). A newer bundle is checked (every file's
     sha256 and the bundle's sha256 against its manifest, allowed file names only), staged, and its self-test
     run in a separate Python. Only then is it installed (the old code kept in previous_loop/) and loaded in
     place: the model stays in memory, the run's state carries on. If the first round on new code fails, the
     old code comes back and that version is never fetched again.
  2. checks the judge stays as it was: a bundle may change the judge's instructions or rule values only together
     with a higher JUDGE_RULES_VERSION, and the run reports that change when it adopts it (core._freeze_rules).
  3. runs the round.
A run that cannot go on (its saved state cannot be read by the code, the judge's frozen files changed, or rounds
keep failing) is followed by a new run, started from the old run's current A, by itself. Only "stop" ends it.

Saved state (code v5): the run's state lives in the desk's private Vercel Blob store (loop/cloud.py), not on
Google Drive. The local disk is a cache: on a fresh machine the newest pack is brought down before the run opens,
and at round boundaries a new pack goes up as the schedule and the store's free monthly allowance permit.

What nothing here can do: start Python again after Colab resets the machine. See the README.
"""
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import types

CODE_VERSION = 9          # the runner's own version (core.CODE_VERSION moves with it from v6 on)
NAME_OK = re.compile(r"^[a-z_]+\.(py|md)$")
REQUIRED = ("__init__.py", "core.py", "tasks.py", "runner.py", "selftest.py", "cloud.py", "judge_instructions.md")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bundle_sha(files):
    """The bundle's hash: one line 'name:sha256' per file, sorted by name."""
    return sha("".join(f"{n}:{files[n]}\n" for n in sorted(files)))


def log(*a):
    print(time.strftime("%H:%M:%S"), "[runner]", *a, flush=True)


def next_run_name(name, base):
    m = re.match(r"^(.*?)(\d+)$", name)
    stem, n = (m.group(1), int(m.group(2))) if m else (name + "-", 1)
    while True:
        n += 1
        cand = f"{stem}{n}"
        if not os.path.exists(os.path.join(base, cand, "state.json")):
            return cand


# ---------------------------------------------------------------------------- which run is active
def active_path(S):
    return os.path.join(S["base"], "ACTIVE_RUN.json")


def active_run(S):
    """The notebook names the run it starts with. After a roll-over the newer run is the active one, so a
    reconnect carries on with it, as long as the notebook still names a run from the same chain."""
    a = {}
    try:
        a = json.load(open(active_path(S)))
    except Exception:
        pass
    if S["run_name"] in a.get("chain", []):
        return a["chain"][-1]
    return S["run_name"]


def set_active(S, name, prev=None):
    """Record `name` as the active run; with prev, as the run that follows prev in the same chain."""
    a = {}
    try:
        a = json.load(open(active_path(S)))
    except Exception:
        pass
    chain = a.get("chain", [])
    if name in chain and prev is None:
        return
    if prev is None or prev not in chain:
        chain = [prev] if prev else []
    chain = chain + [name]
    os.makedirs(S["base"], exist_ok=True)
    json.dump(dict(chain=chain, updated=time.strftime("%Y-%m-%d %H:%M:%S")), open(active_path(S), "w"))


# ---------------------------------------------------------------------------- code updates
def bad_versions(S):
    try:
        return set(json.load(open(os.path.join(S["base"], "BAD_CODE.json"))))
    except Exception:
        return set()


def mark_bad(S, v):
    b = bad_versions(S) | {v}
    json.dump(sorted(b), open(os.path.join(S["base"], "BAD_CODE.json"), "w"))


def running_version(C, code_dir=None):
    """The installed code's version: the highest of core's, this runner's and the installed bundle's manifest."""
    v = max(getattr(C, "CODE_VERSION", 0), CODE_VERSION)
    if code_dir:
        try:
            v = max(v, int(json.load(open(os.path.join(code_dir, "loop", "BUNDLE.json")))["code_version"]))
        except Exception:
            pass
    return v


def fetch_bundle(S, C):
    """Ask the desk for code newer than what runs now. None when there is none (or no desk)."""
    if not S.get("desk_token"):
        return None
    desk = C.Desk(types.SimpleNamespace(desk_url=S["desk_url"], desk_token=S["desk_token"]))
    code, j = desk._req("GET", "/api/code", params={"have": running_version(C, S.get("code_dir"))})
    if code != 200 or not isinstance(j, dict) or j.get("up_to_date"):
        if code not in (200, None):
            log("code check: desk answered", code)
        return None
    return j


def verify_bundle(j, C, code_dir):
    """Returns (manifest, files) or raises ValueError with the reason. Nothing is written here."""
    man, files = j.get("manifest"), j.get("files")
    if not isinstance(man, dict) or not isinstance(files, dict):
        raise ValueError("no manifest or files")
    listed = man.get("files") or {}
    if not set(files) <= set(listed):
        raise ValueError("a file is not in the manifest")
    files = dict(files)
    for n in set(listed) - set(files):           # a delta bundle: unchanged files come from the installed code
        p = os.path.join(code_dir, "loop", n)
        if not NAME_OK.match(n) or not os.path.isfile(p):
            raise ValueError(f"needs a full bundle: no installed {n!r}")
        t = open(p, encoding="utf-8").read()
        want = (listed[n] or {}).get("sha256")
        # a notebook cell may drop or add the final newline when it writes the file: same code, same hash
        files[n] = next((c for c in (t, t.rstrip("\n") + "\n", t.rstrip("\n")) if sha(c) == want), t)
    for n in files:
        if not NAME_OK.match(n):
            raise ValueError(f"file name not allowed: {n!r}")
        if not isinstance(files[n], str) or sha(files[n]) != listed[n].get("sha256"):
            raise ValueError(f"hash mismatch: {n}" + ("" if n in j["files"] else " (installed copy differs: needs a full bundle)"))
    missing = [n for n in REQUIRED if n not in files]
    if missing:
        raise ValueError(f"missing files: {missing}")
    if bundle_sha({n: listed[n]["sha256"] for n in listed}) != man.get("bundle_sha256"):
        raise ValueError("bundle hash mismatch")
    if not isinstance(man.get("code_version"), int) or man["code_version"] <= running_version(C, code_dir):
        raise ValueError("not newer than the running code")
    if man.get("judge_rules_version", 0) < C.JUDGE_RULES_VERSION:
        raise ValueError("would go back to older judge rules")
    if man.get("state_format", 0) < C.STATE_FORMAT:
        raise ValueError("would go back to an older state format")
    if man["judge_rules_version"] == C.JUDGE_RULES_VERSION:
        cur = open(os.path.join(code_dir, "loop", "judge_instructions.md")).read()
        if files["judge_instructions.md"].rstrip("\n") != cur.rstrip("\n"):
            raise ValueError("changes the judge's instructions without raising JUDGE_RULES_VERSION")
    return man, files


def selftest(stage, C, timeout):
    """Runs the new code's self-test in a separate, isolated Python. Returns its last JSON line."""
    cmd = [sys.executable, "-I", "-c",
           f"import sys; sys.path.insert(0, {stage!r}); from loop import selftest; selftest.main()"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    lines = [ln for ln in p.stdout.strip().splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        raise ValueError("self-test failed: " + (p.stderr or p.stdout)[-600:])
    res = json.loads(lines[-1])
    if not res.get("ok"):
        raise ValueError("self-test did not pass: " + json.dumps(res)[:400])
    # The rule values of the new code: unchanged unless the judge's rules version goes up.
    if res.get("judge_rules_version") == C.JUDGE_RULES_VERSION:
        now = {k: getattr(C.Config, "__dataclass_fields__")[k].default for k in C.RULE_KEYS}
        if any(res.get("rules", {}).get(k) != v for k, v in now.items()):
            raise ValueError("changes the judge's rule values without raising JUDGE_RULES_VERSION")
    return res


def install(S, j, C):
    """Check, stage, self-test, install. Returns the manifest, or None (and the reason is logged)."""
    code_dir = S["code_dir"]
    try:
        man, files = verify_bundle(j, C, code_dir)
    except ValueError as e:
        log("new code refused:", e)
        return None
    if man["code_version"] in bad_versions(S):
        return None
    stage = os.path.join(code_dir, "staging")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(os.path.join(stage, "loop"))
    for n, text in files.items():
        with open(os.path.join(stage, "loop", n), "w") as f:
            f.write(text)
    try:
        res = selftest(stage, C, S.get("selftest_timeout", 600))
    except (ValueError, subprocess.TimeoutExpired) as e:
        log(f"new code v{man['code_version']} refused:", str(e)[:400])
        mark_bad(S, man["code_version"])
        return None
    live, prev = os.path.join(code_dir, "loop"), os.path.join(code_dir, "previous_loop")
    shutil.rmtree(prev, ignore_errors=True)
    shutil.copytree(live, prev, ignore=shutil.ignore_patterns("__pycache__"))
    for n in os.listdir(live):
        if n == "__pycache__":
            shutil.rmtree(os.path.join(live, n), ignore_errors=True)
        elif NAME_OK.match(n) and n not in files:
            os.remove(os.path.join(live, n))
    for n in files:
        shutil.copyfile(os.path.join(stage, "loop", n), os.path.join(live, n))
    json.dump(man, open(os.path.join(live, "BUNDLE.json"), "w"), indent=1)
    shutil.rmtree(stage, ignore_errors=True)
    log(f"installed code v{man['code_version']} (self-test: {res.get('summary', 'ok')})")
    return man


def restore_previous(S):
    live, prev = os.path.join(S["code_dir"], "loop"), os.path.join(S["code_dir"], "previous_loop")
    if not os.path.isdir(prev):
        return False
    shutil.rmtree(live, ignore_errors=True)
    shutil.copytree(prev, live)
    return True


def reload_code(engine):
    """Load the installed files in place. The model in memory stays; its class is swapped for the new one."""
    importlib.invalidate_caches()
    for name in ("loop.tasks", "loop.core", "loop.cloud", "loop.selftest", "loop.runner"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
        else:
            importlib.import_module(name)
    C = sys.modules["loop.core"]
    cls = type(engine)
    if cls.__module__ == "loop.core" and hasattr(C, cls.__name__):
        engine.__class__ = getattr(C, cls.__name__)
    elif hasattr(engine, "rebind"):
        engine.rebind(C)
    return C


# ---------------------------------------------------------------------------- running
def make_cloud(S, C):
    """The saved-state keeper. Never raises: without it the loop still runs, on local disk only."""
    try:
        from loop import cloud as K
        desk = C.Desk(types.SimpleNamespace(desk_url=S.get("desk_url", ""), desk_token=S.get("desk_token", "")))
        return K.Cloud(S, desk)
    except Exception as e:
        log("saved state off:", type(e).__name__, str(e)[:160])
        return None


def make_loop(S, C, engine, run, seed="", events=(), cloud=None):
    cfg = C.Config(run_dir=os.path.join(S["base"], run), run_name=run, preset=S.get("preset", "quick"),
                   desk_url=S.get("desk_url", ""), desk_token=S.get("desk_token", ""), seed_from=seed,
                   **S.get("cfg", {}))
    loop = C.Loop(cfg, engine)
    own = list(getattr(loop, "_init_events", []))
    if any(e["step"].startswith("Installed code version") for e in events):   # said once, by the runner
        own = [e for e in own if not e["step"].startswith("Code updated to version")]
    loop._init_events = list(events) + own
    if cloud is not None and getattr(loop.desk, "on", False):
        try:
            from loop import cloud as K
            loop.desk = K.BufferedDesk(loop.desk, cloud)
        except Exception as e:
            log("desk posts not batched:", type(e).__name__, str(e)[:160])
    return loop


def current_dir(S, run):
    try:
        st = json.load(open(os.path.join(S["base"], run, "state.json")))
        return os.path.join(S["base"], run, "archive", f"v{st['current']:03d}")
    except Exception:
        return ""


def ask_human(S, C, run, title, summary, cloud=None):
    """Rounds keep failing in new runs too: the only pause, waiting for the human (retry or stop)."""
    if cloud is not None:
        cloud.flush(force=True)
    desk = C.Desk(types.SimpleNamespace(desk_url=S.get("desk_url", ""), desk_token=S.get("desk_token", "")))
    if not desk.on:
        log(title, "No desk to ask: trying again in", S.get("offline_retry_seconds", 1800), "s.")
        time.sleep(S.get("offline_retry_seconds", 1800))
        return "retry"
    item = desk.post("escalation", run, None, title, summary, options=["retry", "stop"])
    log(title, "Waiting for your answer on the desk.")
    a = desk.wait(item, None, S.get("cfg", {}).get("poll_seconds", 60)) or {}
    return "stop" if a.get("decision") == "stop" else "retry"


def _leave(cloud, result):
    """Before run_forever returns: what the desk has not been sent yet goes out (best effort)."""
    if cloud is not None:
        try:
            cloud.flush(force=True)
        except Exception:
            pass
    return result


def _host(S):
    return {"kaggle": "Kaggle", "colab": "Colab"}.get(str(S.get("host") or "colab"), str(S.get("host")))


def _lease_text(L):
    try:
        from loop import cloud as K
        return K._lease_text(L)
    except Exception:
        return str(L)[:120]


def _note(cloud, run, title, text):
    """A progress note for the desk (the hourly relay reads these), sent at once."""
    if cloud is None:
        return
    try:
        cloud.queue(dict(kind="progress", run=run, round=None, title=title[:300], summary=text[:6000], body={},
                         at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        cloud.flush(force=True)
    except Exception as e:
        log("note not sent:", type(e).__name__, str(e)[:160])


# ---------------------------------------------------------------------------- the base model (code v36)
def _kaggle_session_start():
    """When this Kaggle machine started (its first process), from /proc. None where that cannot be read."""
    try:
        start_ticks = int(open("/proc/1/stat").read().rsplit(")", 1)[1].split()[19])
        btime = next(int(l.split()[1]) for l in open("/proc/stat") if l.startswith("btime"))
        t = btime + start_ticks / os.sysconf("SC_CLK_TCK")
        return t if 0 < time.time() - t < 13 * 3600 else None
    except Exception:
        return None


def _rebuild_engine(engine, C, name):
    """Frees the model in memory and loads base `name` into the same engine object (the notebook keeps its name)."""
    import gc
    import torch
    for k in list(vars(engine)):
        try:
            delattr(engine, k)
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    engine.__class__ = C.UnslothEngine
    C.UnslothEngine.__init__(engine, types.SimpleNamespace(lora_r=C.base_spec(name)["lora_r"], seed=3407),
                             model_name=name)


def _base_step(S, C, engine, cloud, run):
    """Code v36: A, B and the judge share one base model, C.BASE_MODEL. When the engine holds another one, load the
    new base in place (the old run stays saved as it is; step 2 starts a fresh run on the new base). Returns an
    event for the next report, "restart" when this machine shows too few GPUs, or None."""
    want = S.get("base_model") or getattr(C, "BASE_MODEL", None)   # code v37: a notebook may name its own base
    have = C.engine_base(engine) if hasattr(C, "engine_base") else None
    if not want or not have or have == want or type(engine).__name__ != "UnslothEngine":
        return None
    failed_path = os.path.join(S["base"], "BASE_FAILED.json")
    try:
        failed = json.load(open(failed_path))
    except Exception:
        failed = {}
    if failed.get(want):
        log(f"base model {want} failed to load here before: staying on {have}")
        return None
    import torch
    need, n = C.base_spec(want)["gpus"], (torch.cuda.device_count() if torch.cuda.is_available() else 0)
    label, old_label = C.base_spec(want)["label"], C.base_spec(have)["label"]
    if n < need:
        saved = None
        if cloud is not None:
            try:
                saved = cloud.pack(run, reason="before the base model change")
                cloud.pin_run(run)
            except Exception as e:
                log("save before the base change failed:", type(e).__name__, str(e)[:160])
        _note(cloud, run, f"Base model change to {label}: restart needed",
              f"The new base model needs {need} GPUs and this Python process sees {n}. Run {run} ({old_label}) is "
              + ("saved and kept" if saved else "kept at its last save")
              + f". Restart the notebook with both GPUs visible; the loop then loads {label} and starts a fresh run.")
        if cloud is not None:
            cloud.release()
        log(f"Base model {label} needs {need} GPUs; this process sees {n}. Run {run} saved: restart with both GPUs.")
        return "restart"
    log(f"Switching the base model: {have} -> {want} (A, B and the judge together)")
    t0 = time.time()
    try:
        _rebuild_engine(engine, C, want)
    except Exception as e:
        traceback.print_exc()
        failed[want] = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            json.dump(failed, open(failed_path, "w"))
        except Exception:
            pass
        log(f"Loading {want} failed ({type(e).__name__}): going back to {have}")
        _rebuild_engine(engine, C, have)
        _note(cloud, run, f"Base model change to {label} failed: staying on {old_label}",
              f"Loading {label} failed with {type(e).__name__}: {str(e)[:400]}. The loop went back to {old_label} "
              f"and carries on with run {run}. It will not try {label} again on this machine.")
        return dict(step=f"Base model change to {label} failed ({type(e).__name__})", result=f"stayed on {old_label}",
                    improved=f"Nothing lost: run {run} carries on as it was.")
    return dict(step=f"Base model changed: {old_label} -> {label} (A, B and the judge share it)",
                result=f"loaded in {time.time() - t0:.0f} s",
                modified=f"{label} in 4 bit over {need} GPU(s), LoRA rank {C.base_spec(want)['lora_r']}, adapters "
                         f"stored as {C.base_spec(want)['adapter_dtype']}. Runs made on {old_label} stay saved as "
                         "they are; their adapters fit no other base, so the new base starts a fresh run at v0.",
                improved="A bigger model proposes, solves and judges; the human asked for all three to change together.")


def _session_end(S, cloud, run, loop):
    """Before the host's time limit: save the run at once, free the lock, say a restart is needed."""
    rnd = None
    try:
        rnd = loop.S.state.get("round")
    except Exception:
        pass
    saved = None
    if cloud is not None:
        try:
            saved = cloud.pack(run, reason="session end")
        except Exception as e:
            log("final save failed:", type(e).__name__, str(e)[:160])
    host = _host(S)
    how = ("On Kaggle: open the notebook, Save Version, then Save & Run All." if host == "Kaggle"
           else "Run the notebook again (Run all).")
    _note(cloud, run, f"{host} session ended, restart needed",
          f"{host} ends sessions at 12 hours, so this one stopped cleanly between rounds. Run {run} "
          + (f"is saved after round {rnd}" if saved else "was saved at its last regular save")
          + f" and carries on from there in the next session. {how}")
    if cloud is not None:
        cloud.release()
    log(f"Session time is nearly up: run {run} saved, lock released. Start a new session to carry on.")
    return _leave(cloud, "session_end")


def run_forever(S, engine, _carry=None):
    """S: base (folder of runs), run_name, preset, desk_url, desk_token, code_dir (folder holding loop/),
    optional cfg (extra Config fields), max_rounds (tests), retry_seconds, max_new_runs."""
    C = sys.modules.get("loop.core") or importlib.import_module("loop.core")
    carry = _carry or {}
    cloud = make_cloud(S, C)
    events = list(carry.get("events", []))
    if not carry and cloud is not None:
        note = S.pop("restored_note", None) or cloud.restore()   # a fresh machine: the newest saved pack first
        if note:
            events.append(dict(step="Run state restored from the desk's store", result="carried on",
                               modified=note[0].upper() + note[1:] + ".",
                               improved="Nothing lost across the machine change: every file's hash was checked."))
    run = carry.get("run") or active_run(S)
    seed = carry.get("seed", "")
    if str(S.get("host") or "") == "kaggle" and not S.get("stop_at_checked"):
        S["stop_at_checked"] = True              # code v36: a restarted kernel still ends with the machine's 12 hours
        t = _kaggle_session_start()
        if t:
            S["stop_at"] = min(S.get("stop_at") or float("inf"), t + 11.5 * 3600)
    just_updated = carry.get("just_updated")          # a code version whose first round has not passed yet
    rounds_done, fails = carry.get("rounds_done", 0), 0
    new_runs_failing = carry.get("new_runs_failing", 0)
    set_active(S, run)
    loop = None
    # one machine at a time: take the desk's lock (Kaggle and Colab never run the same run together)
    if cloud is not None and getattr(cloud, "on", False) and hasattr(cloud, "acquire") and not S.get("lease_held"):
        try:
            got = cloud.acquire(run, force=bool(S.get("take_over")))
        except Exception as e:
            got = None
            log("lock check skipped:", type(e).__name__, str(e)[:160])
        if got is False:
            who = _lease_text(getattr(cloud, "lease_info", None))
            log(f"Another machine holds run {run} ({who}). Not starting here, so two machines never run it at once. "
                "To move it here anyway, set TAKE_OVER = True and run again.")
            _note(cloud, run, f"{_host(S)} did not start: another machine is running the loop",
                  f"The desk's lock is held by {who}. This machine stopped without touching the run. "
                  "Nothing is needed unless that machine is gone: the lock then runs out by itself.")
            return _leave(cloud, "locked")
    sw = None
    try:
        sw = _base_step(S, C, engine, cloud, run)
    except Exception as e:
        traceback.print_exc()
        log("base model step skipped:", type(e).__name__, str(e)[:160])
    if sw == "restart":
        return _leave(cloud, "restart_for_base")
    if isinstance(sw, dict):
        events.append(sw)
    while True:
        # the lock: if another machine took the run, this one stops before touching it again
        if cloud is not None and getattr(cloud, "lease_lost", None):
            log("Another machine took this run over: stopping here.")
            _note(cloud, run, f"{_host(S)} stopped: the run moved to another machine",
                  f"The desk's lock is now held by {_lease_text(cloud.lease_lost)}.")
            return _leave(cloud, "lease_lost")
        # a session with a time limit (Kaggle: 12 hours) ends cleanly before the next round would not fit
        if S.get("stop_at") and loop is not None:
            secs = S.get("round_secs") or []
            est = max(secs[-3:] or [2400]) * 1.3 + 600
            if time.time() + est > S["stop_at"]:
                return _session_end(S, cloud, run, loop)
        # 0. save the run's state to the desk's store when due; free old local copies
        if cloud is not None:
            try:
                cloud.boundary(run)
            except Exception as e:
                log("saving skipped:", type(e).__name__, str(e)[:160])
            if getattr(cloud, "lease_lost", None):
                continue                              # stop at the top, before the run is touched again
        # 1. newer code? (at the round boundary, before the run is touched)
        j = None
        try:
            j = fetch_bundle(S, C)
        except Exception as e:
            log("code check skipped:", type(e).__name__, str(e)[:160])
        if j:
            man = install(S, j, C)
            if man:
                reload_code(engine)
                note = man.get("notes") or ""
                ev = dict(step=f"Installed code version {man['code_version']} by itself",
                          result="verified and loaded",
                          modified=(note + " " if note else "") + "Checked: every file's hash, the bundle's hash, and "
                                   "the new code's self-test in a separate Python.",
                          improved="The run carries on with the same state, versions and waiting questions. "
                                   f"Judge's rules: v{man.get('judge_rules_version')}.")
                new = sys.modules["loop.runner"]
                return new.run_forever(S, engine, dict(run=run, seed=seed, events=events + [ev],
                                                       just_updated=man["code_version"], rounds_done=rounds_done,
                                                       new_runs_failing=new_runs_failing))
        # 2. open the run (a new one when this one cannot go on)
        if loop is None:
            st_run = None
            try:
                st_run = json.load(open(os.path.join(S["base"], run, "state.json")))
            except Exception:
                pass
            eb = C.engine_base(engine) if hasattr(C, "engine_base") else None
            if st_run and eb and C.run_base(st_run) != eb:      # code v36: a run made on another base model
                old, run = run, next_run_name(run, S["base"])
                if cloud is not None:
                    try:
                        if not any(p.get("run") == old and p.get("round") == st_run.get("round")
                                   for p in cloud.ledger.pinned()):
                            cloud.pack(old, reason="kept: last save before the base model change")
                        cloud.pin_run(old)
                    except Exception as e:
                        log("saving the old run before the base change failed:", type(e).__name__, str(e)[:160])
                lab = C.base_spec(eb)["label"]
                log(f"Run '{old}' was made on {C.run_base(st_run)}; the base is now {eb}. Starting run '{run}' at v0.")
                events = events + [dict(step=f"Run {old} stays saved; new run {run} starts on {lab}",
                                        result=f"new run {run} at v0 (the plain {lab})",
                                        modified=f"Run {old} ({C.base_spec(C.run_base(st_run))['label']}, A = "
                                                 f"v{st_run.get('current')}, {st_run.get('round')} rounds) is kept "
                                                 "in the desk's store and is not deleted. Its adapters fit only its "
                                                 f"own base, so {run} starts fresh, with a fresh frozen judge (the "
                                                 f"plain {lab}) and a fresh secret.",
                                        improved="Same task types, rules, procedure and tools; only the model changed.")]
                seed = ""
                set_active(S, run, old)
            try:
                loop = make_loop(S, C, engine, run, seed, events, cloud=cloud)
                events, seed = [], ""
                loop.post_events_now()
            except C.RunCannotContinue as e:
                old, run = run, next_run_name(run, S["base"])
                seed = "" if isinstance(e, getattr(C, "BaseChanged", ())) else current_dir(S, old)
                log(f"Run '{old}' cannot go on ({e}). Starting run '{run}' from its current A.")
                events = events + [dict(step=f"Run {old} could not go on: {e}", result=f"new run {run} started by itself",
                               modified=getattr(e, "modified", None) or None,
                               improved=f"Nothing lost: {run} starts from {old}'s current A"
                                        + (f" ({os.path.basename(seed)})" if seed else " (none found: the base model)")
                                        + ", with a fresh frozen judge (the plain base model) and fresh secret.")]
                set_active(S, run, old)
                continue
        # 3. the round
        try:
            t0 = time.time()
            r = loop.round()
            S["round_secs"] = (S.get("round_secs") or [])[-9:] + [round(time.time() - t0)]
            fails, new_runs_failing, just_updated = 0, 0, None
        except KeyboardInterrupt:
            log("Interrupted by hand: stopping. Run the cell again to carry on.")
            return _leave(cloud, "interrupted")
        except Exception as e:
            fails += 1
            traceback.print_exc()
            if just_updated:
                log(f"The first round on code v{just_updated} failed: going back to the previous code.")
                mark_bad(S, just_updated)
                if restore_previous(S):
                    reload_code(engine)
                    ev = dict(step=f"Code version {just_updated} failed its first round ({type(e).__name__})",
                              result="previous code restored by itself",
                              improved="Nothing lost: the round is run again on the code that worked. "
                                       "That version will not be installed again.")
                    new = sys.modules["loop.runner"]
                    return new.run_forever(S, engine, dict(run=run, events=[ev], rounds_done=rounds_done,
                                                           new_runs_failing=new_runs_failing))
            try:
                import torch
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
            if fails >= S.get("max_fails", 3):
                new_runs_failing += 1
                if new_runs_failing > S.get("max_new_runs", 2):
                    ans = ask_human(S, C, run, "The loop keeps failing, in new runs too",
                                    f"Last error: {type(e).__name__}: {str(e)[:500]}. Answer retry to try again, "
                                    "stop to stop.", cloud=cloud)
                    if ans == "stop":
                        return _leave(cloud, "stopped")
                    new_runs_failing, fails = 0, 0
                    continue
                old, run = run, next_run_name(run, S["base"])
                seed = current_dir(S, old)
                log(f"{fails} failures in a row on run '{old}': starting run '{run}' from its current A.")
                events = [dict(step=f"Run {old}: {fails} rounds in a row failed ({type(e).__name__}: {str(e)[:160]})",
                               result=f"new run {run} started by itself",
                               improved=f"{run} starts from {old}'s current A with a fresh frozen judge. "
                                        f"{old} stays on disk as it was.")]
                set_active(S, run, old)
                loop, fails = None, 0
                continue
            time.sleep(S.get("retry_seconds", 60))
            continue
        if r is None:
            log("Stopped: you answered stop (STOP file in the run folder).")
            return _leave(cloud, "stopped")
        rounds_done += 1
        if S.get("max_rounds") and rounds_done >= S["max_rounds"]:
            return _leave(cloud, "max_rounds")
