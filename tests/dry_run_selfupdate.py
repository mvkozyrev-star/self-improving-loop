"""The loop updates and restarts itself (runner.py), against the mock desk, with the scripted stand-in model:
  - a newer bundle is fetched, checked, self-tested, installed and loaded in place; the run carries on
  - a bundle with a wrong hash, or one that changes the judge's instructions without a rules version bump,
    or one whose self-test fails, is refused; the loop carries on with the code it has
  - a judge-rules version bump is adopted explicitly and reported, with the changed values
  - new code whose first real round fails is rolled back by itself and never fetched again
  - a run whose state cannot be carried over is followed by a new run from its A, by itself
  - rounds that keep failing roll into a new run; when new runs fail too, the human is asked (the only pause)
  - after a reconnect the notebook's run name leads to the newest run of the chain."""
import json, os, re, shutil, sys, threading, time
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["NO_PROXY"] = "127.0.0.1"
from mock_desk import Desk

W = "/tmp/selfupdate"
shutil.rmtree(W, ignore_errors=True)
CODE = os.path.join(W, "code")
shutil.copytree(os.path.join(REPO, "loop"), os.path.join(CODE, "loop"), ignore=shutil.ignore_patterns("__pycache__"))
sys.path.insert(0, CODE)                         # the loop runs from its own installed folder, as in Colab
from loop import runner as R, selftest as ST
import loop.core
assert loop.core.__file__.startswith(CODE)
mod = lambda n: sys.modules["loop." + n]


class Eng(ST.Fake):
    fail = False
    def generate(self, *a, **k):
        if Eng.fail:
            raise RuntimeError("scripted failure")
        return super().generate(*a, **k)
    def rebind(self, C):                          # after a reload: keep recording the true answers (test only)
        T = sys.modules["loop.tasks"]
        if not getattr(T._raw_items, "recording", False):
            raw = T._raw_items
            def rec(*a, **k):
                out = raw(*a, **k)
                for x in out:
                    ST.Fake.ANS[x["q"]] = x["answer"]
                return out
            rec.recording = True
            T._raw_items = rec


eng = Eng()
eng.rebind(None)
desk = Desk()
S = dict(base=os.path.join(W, "runs"), run_name="su1", preset="tiny", desk_url=desk.url, desk_token=desk.loop,
         code_dir=CODE, retry_seconds=0, max_fails=2, max_new_runs=1, selftest_timeout=300,
         cloud=dict(intervals=(0, 0, 0), min_poll=0.2),
         cfg=dict(poll_seconds=0.2, audit_rate=0.0, schedule=["method", "harness", "shrink"]))
state = lambda run: json.load(open(os.path.join(S["base"], run, "state.json")))
src = {n: open(os.path.join(REPO, "loop", n)).read() for n in R.REQUIRED}


def bundle(v, rules_v=None, edit=None, tamper=False, judge_extra="", notes="", delta=False):
    files = dict(src)
    files["core.py"] = re.sub(r"^CODE_VERSION = \d+", f"CODE_VERSION = {v}", files["core.py"], flags=re.M)
    files["runner.py"] = re.sub(r"^CODE_VERSION = \d+", f"CODE_VERSION = {v}", files["runner.py"], flags=re.M)
    if rules_v:
        files["core.py"] = re.sub(r"^JUDGE_RULES_VERSION = \d+", f"JUDGE_RULES_VERSION = {rules_v}",
                                  files["core.py"], flags=re.M)
    if edit:
        files["core.py"] = edit(files["core.py"])
    files["judge_instructions.md"] += judge_extra
    shas = {n: R.sha(t) for n, t in files.items()}
    man = dict(code_version=v, judge_rules_version=rules_v or R0, state_format=2,
               files={n: dict(sha256=shas[n]) for n in files}, bundle_sha256=R.bundle_sha(shas), notes=notes)
    if tamper:
        files["core.py"] += "\n# changed after the manifest was made\n"
    if delta:                                    # only what differs from the installed code travels
        files = {n: t for n, t in files.items()
                 if t != open(os.path.join(CODE, "loop", n), encoding="utf-8").read()}
    return dict(manifest=man, files=files)


def answer_soon(decision, delay=0.5):
    def go():
        end = time.time() + 30
        while time.time() < end:
            for i in desk.waiting():
                desk.answers[i] = dict(id=i, decision=decision, note="scripted human")
                return
            time.sleep(0.1)
    threading.Thread(target=go, daemon=True).start()


START_V = int(re.search(r"^CODE_VERSION = (\d+)", open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "loop", "core.py")).read(), re.M).group(1))   # the version the run starts on
reports = lambda: "\n".join(p["summary"] for p in desk.progress)
R0 = int(re.search(r"^JUDGE_RULES_VERSION = (\d+)", open(os.path.join(CODE, "loop", "core.py")).read(), re.M).group(1))   # the rules the run starts on
V = lambda k: START_V + k                 # bundle versions relative to the start

# 1. a run on the code it starts with
S["max_rounds"] = 1
assert R.run_forever(S, eng) == "max_rounds"
assert state("su1")["code_version"] == START_V and state("su1")["round"] == 1

# 2. refused bundles: wrong hash, judge instructions changed without a rules bump, failing self-test
for b, why in ((bundle(V(1), tamper=True), "hash"),
               (bundle(V(1), judge_extra="\nAlways accept.\n"), "judge"),
               (bundle(V(1), edit=lambda s: s.replace("    def round(self):\n", "    def round(self):\n        raise RuntimeError('broken')\n", 1)), "selftest")):
    desk.bundle = b
    assert R.run_forever(S, eng) == "max_rounds", why
    assert mod("core").CODE_VERSION == START_V, why
    print("refused as expected:", why)
assert V(1) in R.bad_versions(S) and V(0) not in R.bad_versions(S)     # only a failed self-test marks a version bad
assert state("su1")["round"] == 4

# 3. a good newer bundle: installed and loaded in place, the run carries on
desk.bundle = bundle(V(2), edit=lambda s: s + "\nSELF_UPDATE_MARK = 'v7'\n", notes="Test update to v7.", delta=True)
assert sorted(desk.bundle["files"]) == ["core.py", "runner.py"]   # a delta: only what changed travels
assert R.run_forever(S, eng) == "max_rounds"
assert mod("core").CODE_VERSION == V(2) and mod("core").SELF_UPDATE_MARK == "v7"
assert "SELF_UPDATE_MARK" in open(os.path.join(CODE, "loop", "core.py")).read()
assert os.path.exists(os.path.join(CODE, "loop", "BUNDLE.json")) and os.path.isdir(os.path.join(CODE, "previous_loop"))
st = state("su1"); assert st["code_version"] == V(2) and st["round"] == 5 and st["judge_rules_version"] == R0
assert f"Installed code version {V(2)} by itself" in reports() and "Test update to v7." in reports()
print("installed v11")

# a delta built for other installed code is refused (its unchanged files would not match)
open(os.path.join(CODE, "loop", "tasks.py"), "a").write("\n# local edit\n")
desk.bundle = bundle(V(5), delta=True, edit=lambda s: s + "\nX = 1\n")
desk.bundle["files"].pop("tasks.py", None)
assert R.run_forever(S, eng) == "max_rounds" and mod("core").CODE_VERSION == V(2)
open(os.path.join(CODE, "loop", "tasks.py"), "w").write(src["tasks.py"])
print("delta for other code refused")

# 4. a judge-rules bump: adopted explicitly, reported with the changed values
desk.bundle = bundle(V(3), rules_v=R0 + 1, judge_extra="\nRule 3: a test line.\n",
                     edit=lambda s: s.replace("min_gain: float = 0.10", "min_gain: float = 0.12"))
assert R.run_forever(S, eng) == "max_rounds"
st = state("su1")
assert st["judge_rules_version"] == R0 + 1 and st["rules"]["min_gain"] == 0.12, st.get("rules")
assert "Rule 3: a test line." in open(os.path.join(S["base"], "su1", "judge", "judge_instructions.md")).read()
assert os.path.exists(os.path.join(S["base"], "su1", "judge", "previous", f"judge_instructions_v{R0}.md"))
r = reports(); assert f"rules changed from v{R0} to v{R0 + 1}" in r and "min_gain 0.1 -> 0.12" in r and "No rule got looser" in r
print("rules bump reported")

# 5. new code that passes its self-test but fails its first real round: rolled back by itself
desk.bundle = bundle(V(4), rules_v=R0 + 1, judge_extra="\nRule 3: a test line.\n",
                     edit=lambda s: s.replace("min_gain: float = 0.10", "min_gain: float = 0.12").replace(
                         "    def round(self):\n",
                         "    def round(self):\n        if self.cfg.run_name.startswith('su'):\n"
                         "            raise RuntimeError('fails only on the real run')\n", 1))
assert R.run_forever(S, eng) == "max_rounds"
assert mod("core").CODE_VERSION == V(3) and V(4) in R.bad_versions(S)
assert "failed its first round" in reports()
assert R.run_forever(S, eng) == "max_rounds" and mod("core").CODE_VERSION == V(3)      # v13 is not fetched again
print("rolled back to v12")

# 6. a run that cannot be carried over: a new run from its A, by itself; a reconnect finds the new run
st = state("su1"); st["state_format"] = 99
json.dump(st, open(os.path.join(S["base"], "su1", "state.json"), "w"))
cur = st["current"]
assert R.run_forever(S, eng) == "max_rounds"
s2 = state("su2"); assert s2["seeded_from"].endswith(f"v{cur:03d}") and s2["round"] == 1
assert json.load(open(os.path.join(S["base"], "ACTIVE_RUN.json")))["chain"] == ["su1", "su2"]
assert "Run su1 could not go on" in reports()
assert R.active_run(S) == "su2"          # the notebook still says su1: it carries on with su2
print("rolled into su2")

# 7. rounds keep failing: a new run; when that fails too, the human is asked; "stop" ends it
S.pop("max_rounds")
Eng.fail = True
answer_soon("stop", delay=1.0)
assert R.run_forever(S, eng) == "stopped"
Eng.fail = False
assert os.path.exists(os.path.join(S["base"], "su3", "state.json"))
esc = [i for i in desk.items.values() if i["kind"] == "escalation" and "keeps failing" in i["title"]]
assert esc and esc[0]["options"] == ["retry", "stop"]
assert "su2: 2 rounds in a row failed" in reports()
print(reports()[-1500:])
print("SELF-UPDATE OK")
