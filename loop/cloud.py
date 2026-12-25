"""Keeps the run's state in the desk's private Vercel Blob store, in place of Google Drive.

The local disk is only a cache. Every so often, at a round boundary, the runner saves a pack (at once when A
changes, so a lost machine never takes a kept improvement with it):
  - one tar.gz of the run's small files (state, cards, reports, progress, the judge's frozen files except its weights),
  - the few large files a resumed run needs (the judge's adapter, A's adapter, the adapter an audit could revert to,
    the candidates waiting for an answer), each stored once under its sha256, gzip'd.
The pointer to the newest pack rides on the desk's progress record, so it costs no extra write. A fresh Colab
machine reads the pointer, downloads the pack and the large files, checks every hash, and carries on.

The loop never holds a store token: the desk signs one address per file, valid 30 minutes, for one operation.

Hobby (free) limits of the store, and how this stays inside them:
  1 GB stored: only the newest two packs and the large files they name are kept; the rest is deleted (free).
  2,000 writes a month: routine desk posts are collected and sent as one batch about once an hour; a pack goes up
    after every finished round (code v38: a session that ends unannounced then loses at most the round under way;
    3 writes a round, and the batch rides along), every 30 minutes at most when the month runs ahead of pace, and
    every two hours or more near the limit. The month's count travels inside each pack, so a fresh machine keeps it. A ledger counts every write; when the month's count runs ahead of an even pace the
    intervals stretch, and near the limit only a few sends a day go out. Questions for the human always go out.
  10,000 reads a month: answer checks for open audits are spaced out (one check per item per 10 minutes or more).
Nothing here may stop the loop: every failure is logged and skipped, and tried again at a later boundary.
"""
import calendar
import gzip
import hashlib
import json
import os
import re
import secrets
import shutil
import tarfile
import time

ROUTINE = ("report", "status", "progress")
LIMIT_ADV = 2000          # Hobby: advanced operations (writes, signed tokens counted too) per month
PACE_ADV = 1650           # what an even pace may spend over a whole month
HARD_ADV = 1850           # past this only the minimum goes out
LIMIT_SIMPLE = 10000
MAX_STORED = 650 * 1024 * 1024    # code v37: the main loop's part of the 1 GB (a second loop keeps its own part)
SHARE = 0.5                       # code v37: two loops (Kaggle and Colab) share the month's writes and reads
PRIOR_USE = {"2026-12": 450}   # writes the desk made this month before the ledger existed (generous estimate)
INTERVALS = {                  # minutes between sends: (flush, pack, answer check per item)
    "normal": (60, 120, 10),
    "thrift": (180, 360, 30),
    "minimal": (720, 1440, 120),
}
ROUND_PACK = {"normal": 0, "thrift": 30, "minimal": None}   # code v38: minutes after a pack before a finished
                                                            # round is saved too (None: only the schedule above)
LEDGER = "CLOUD_LEDGER.json"
OUTBOX = "CLOUD_OUTBOX.json"
PINNED = "PINNED_PACKS.json"    # code v36: packs kept for good (a run made on an earlier base model), never deleted
BASE_FILES = ("ACTIVE_RUN.json", "BAD_CODE.json", PINNED)


def log(*a):
    print(time.strftime("%H:%M:%S"), "[cloud]", *a, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _jload(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------- talking to the desk
class DeskTransport:
    """The desk's /api/state and /api/items, plus plain PUT/GET on the signed addresses it hands out."""

    def __init__(self, desk):
        self.desk = desk

    @property
    def on(self):
        return bool(getattr(self.desk, "on", False))

    def latest(self):
        code, j = self.desk._req("GET", "/api/state", params={"op": "latest"})
        if code != 200 or not isinstance(j, dict):
            raise IOError(f"desk answered {code} for the latest pack")
        return j.get("state_pack")

    def sign(self, items):
        code, j = self.desk._req("POST", "/api/state", json=dict(op="sign", items=items))
        if code != 200 or not isinstance(j, dict) or len(j.get("items") or []) != len(items):
            raise IOError(f"desk answered {code} when asked to sign {len(items)} address(es): {str(j)[:200]}")
        return [it["url"] for it in j["items"]]

    def put(self, url, path):
        import requests
        with open(path, "rb") as f:
            r = requests.put(url, data=f, timeout=900)
        if r.status_code >= 300:
            raise IOError(f"upload answered {r.status_code}: {r.text[:200]}")

    def get(self, url, dest):
        import requests
        with requests.get(url, stream=True, timeout=900) as r:
            if r.status_code != 200:
                raise IOError(f"download answered {r.status_code}")
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)

    def batch(self, entries, state_pack=None, delete=(), lease=None):
        body = dict(kind="batch", entries=entries, state_pack=state_pack, delete=list(delete))
        if lease:
            body["lease"] = lease
        code, j = self.desk._req("POST", "/api/items", json=body)
        if code != 201:
            raise IOError(f"desk answered {code} to a batch: {str(j)[:200]}")
        return j

    def lease(self, action, lease, force=False):
        """The run's lock on the desk. Returns (ok, lease); ok is None when the desk has no lock yet."""
        code, j = self.desk._req("POST", "/api/state", json=dict(op="lease", action=action, lease=lease, force=force))
        if code == 400 and isinstance(j, dict) and "op must be" in str(j.get("error", "")):
            return None, None                         # an older desk: no lock to take
        if code in (200, 409) and isinstance(j, dict):
            return (bool(j.get("ok")) if code == 200 else False), j.get("lease")
        raise IOError(f"desk answered {code} to a lease {action}: {str(j)[:200]}")


class MemoryTransport:
    """For tests and the self-test: the same behaviour, kept in memory."""

    def __init__(self):
        self.blobs, self.pointer, self.batches, self.on = {}, None, [], True

    def latest(self):
        return self.pointer

    def sign(self, items):
        return [f"mem://{it['method']}/{it['path']}" for it in items]

    def put(self, url, path):
        self.blobs[url.split("/", 3)[3]] = open(path, "rb").read()

    def get(self, url, dest):
        p = url.split("/", 3)[3]
        if p not in self.blobs:
            raise IOError("404 " + p)
        open(dest, "wb").write(self.blobs[p])

    def batch(self, entries, state_pack=None, delete=(), lease=None):
        self.batches.append(dict(entries=list(entries), state_pack=state_pack, delete=list(delete), lease=lease))
        lost = bool(lease) and not self._apply(lease, False, renew=True)
        if state_pack and not lost:
            self.pointer = dict(state_pack)
        for p in ([] if lost else delete):
            self.blobs.pop(p, None)
        out = dict(filed=len(entries))
        if lease:
            out.update(lease=self.held, lease_lost=lost)
        return out

    held, gen = None, 0                               # the lock, as the desk keeps it

    def _apply(self, L, force, renew=False):          # same rules as the desk's applyLease
        cur, now = self.held, time.time()
        live = bool(cur) and cur["expires_t"] > now
        if renew:
            if int(L.get("gen") or 0) != self.gen or (live and cur["holder"] != L["holder"]):
                return False
            gen = self.gen
        else:
            if live and cur["holder"] != L["holder"] and not force:
                return False
            gen = self.gen if live and cur["holder"] == L["holder"] else self.gen + 1
        self.gen = gen
        self.held = dict(L, gen=gen, expires_t=now + int(L.get("ttl_min") or 180) * 60)
        return True

    def lease(self, action, lease, force=False):
        if action == "release":
            if self.held and self.held["holder"] == lease["holder"]:
                self.held = None
            return True, self.held
        ok = self._apply(lease, force)
        return ok, self.held


# ---------------------------------------------------------------------------- the ledger
class Ledger:
    share = SHARE                                 # code v37: this loop's part of the store's monthly allowance

    def __init__(self, base, now=time.time):
        self.path = os.path.join(base, LEDGER)
        self.now = now
        self.d = _jload(self.path, {})
        self.d.setdefault("packs", [])
        self.d.setdefault("uploaded", {})          # sha256 -> stored size (gz)
        self.d.setdefault("hash_cache", {})        # relpath -> [size, mtime, sha256]
        self.d.setdefault("last_flush", 0)
        self.d.setdefault("last_pack", 0)
        self.d.setdefault("answer_checks", {})
        self._roll()

    def _roll(self):
        m = time.strftime("%Y-%m", time.gmtime(self.now()))
        if self.d.get("month") != m:
            self.d["month"], self.d["adv"], self.d["simple"] = m, PRIOR_USE.get(m, 0), 0

    def save(self):
        try:
            _jdump(self.d, self.path)
        except Exception as e:
            log("ledger not saved:", e)

    def count(self, adv=0, simple=0):
        self._roll()
        self.d["adv"] += adv
        self.d["simple"] += simple
        self.save()

    def mode(self):
        """normal, thrift or minimal, from how the month's writes compare with an even pace."""
        self._roll()
        t = time.gmtime(self.now())
        days = calendar.monthrange(t.tm_year, t.tm_mon)[1]
        start = calendar.timegm((t.tm_year, t.tm_mon, 1, 0, 0, 0))
        frac = min(1.0, max(0.0, (self.now() - start) / (days * 86400)))
        sh = self.share
        allowed = (150 + PACE_ADV * frac) * sh
        adv, simple = self.d["adv"], self.d["simple"]
        if adv >= HARD_ADV * sh or adv >= allowed + 150 * sh or simple >= 0.9 * LIMIT_SIMPLE * sh:
            return "minimal"
        if adv >= allowed or simple >= (0.3 + 0.6 * frac) * LIMIT_SIMPLE * sh:
            return "thrift"
        return "normal"

    def pinned(self):
        p = _jload(os.path.join(os.path.dirname(self.path), PINNED), [])
        return p if isinstance(p, list) else []

    def stored(self):
        pins = self.pinned()
        return (sum(self.d["uploaded"].values()) + sum(p.get("size", 0) for p in self.d["packs"])
                + sum(p.get("size", 0) + sum((p.get("file_sizes") or {}).values()) for p in pins))


# ---------------------------------------------------------------------------- the desk, with routine posts batched
class BufferedDesk:
    """Wraps core.Desk. Routine posts (reports, progress) are kept in an outbox file and sent in one batch by
    Cloud.flush. Questions for the human (escalations, audits) go out at once, after the outbox, so the order holds.
    Answer checks are spaced out; waiting for an answer polls no more than every few minutes."""

    def __init__(self, desk, cloud):
        self._desk, self._cloud = desk, cloud
        self.url, self.token, self.on = desk.url, desk.token, desk.on

    def __getattr__(self, name):
        return getattr(self._desk, name)

    def _req(self, *a, **k):
        return self._desk._req(*a, **k)

    def post(self, kind, run, rnd, title, summary, body=None, options=None):
        if not self.on:
            return None
        if kind in ROUTINE:
            version = body.get("version") if isinstance(body, dict) else None
            return self._cloud.queue(dict(kind=kind, run=run, round=rnd, title=str(title)[:300],
                                          summary=str(summary or "")[:6000], body=dict(version=version),
                                          at=utc_now()))
        self._cloud.flush(force=True)
        self._cloud.ledger.count(adv=2)
        return self._desk.post(kind, run, rnd, title, summary, body=body, options=options)

    def answer(self, item_id):
        if not (self.on and item_id):
            return None
        led = self._cloud.ledger
        gap = self._cloud._interval(2)
        last = led.d["answer_checks"].get(item_id, 0)
        if gap and time.time() - last < gap:
            return None
        led.d["answer_checks"][item_id] = time.time()
        if len(led.d["answer_checks"]) > 200:
            for k in sorted(led.d["answer_checks"], key=led.d["answer_checks"].get)[:100]:
                led.d["answer_checks"].pop(k, None)
        led.count(simple=1)
        return self._desk.answer(item_id)

    def wait(self, item_id, minutes, poll):
        floor = self._cloud.opts.get("min_poll", 180 if self._cloud.ledger.mode() == "normal" else 600)
        poll = max(poll or 0, floor)
        end = time.time() + minutes * 60 if minutes is not None else float("inf")
        while time.time() < end:
            self._cloud.ledger.count(simple=1)
            a = self._desk.answer(item_id)
            if a:
                return a
            time.sleep(poll)
        return None


# ---------------------------------------------------------------------------- packs
def _needed_big(run_dir, st):
    """The large files a resumed run needs, as paths relative to run_dir."""
    need = ["judge/judge_adapter.safetensors"]
    cur = st.get("current")
    if cur is not None:
        need.append(f"archive/v{cur:03d}/adapter.safetensors")
    for au in st.get("audits", []):
        if au.get("version") == cur and au.get("parent") is not None:
            need.append(f"archive/v{au['parent']:03d}/adapter.safetensors")
    for p in st.get("parked", []):
        cd = p.get("cand_dir") or ""
        rel = os.path.relpath(cd, run_dir) if os.path.isabs(cd) else cd
        if rel and not rel.startswith(".."):
            need.append(os.path.join(rel, "adapter.safetensors"))
    out = []
    for r in need:
        if r not in out and os.path.isfile(os.path.join(run_dir, r)):
            out.append(r)
    return out


def _small_files(run_dir, st):
    """Every file but the large ones; old rounds' bench caches stay out (only a running round reads its own)."""
    keep_bench_from = int(st.get("round", 0)) - 2
    for root, dirs, files in os.walk(run_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for n in sorted(files):
            if n.endswith(".safetensors") or n.endswith(".tmp"):
                continue
            rel = os.path.relpath(os.path.join(root, n), run_dir)
            m = re.match(r"^rounds/r(\d+)/", rel)
            if n.startswith("bench_") and m and int(m.group(1)) < keep_bench_from:
                continue
            yield rel


def _safe_extract(tar_path, dest):
    with tarfile.open(tar_path, "r:gz") as t:
        for m in t.getmembers():
            name = m.name
            if name.startswith("/") or ".." in name.split("/") or not (m.isfile() or m.isdir()):
                raise IOError(f"unsafe entry in pack: {name!r}")
            target = os.path.join(dest, name)
            if m.isdir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with t.extractfile(m) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)


def _rewrite_paths(obj, old, new):
    if isinstance(obj, str):
        return new + obj[len(old):] if old and (obj == old or obj.startswith(old.rstrip("/") + "/")) else obj
    if isinstance(obj, list):
        return [_rewrite_paths(x, old, new) for x in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_paths(v, old, new) for k, v in obj.items()}
    return obj


class Cloud:
    """S: the runner's settings (base, desk_url, desk_token, optional cloud: {...} overrides)."""

    def __init__(self, S, desk=None, transport=None, now=time.time):
        self.S, self.base, self.now = S, S["base"], now
        self.transport = transport or (DeskTransport(desk) if desk is not None else None)
        self.ledger = Ledger(self.base, now)
        self.outbox_path = os.path.join(self.base, OUTBOX)
        self.tmp = os.path.join(self.base, ".cloud_tmp")
        self.opts = dict(S.get("cloud") or {})
        if self.opts.get("share"):
            self.ledger.share = float(self.opts["share"])
        self.max_stored = int(self.opts.get("max_mb") or MAX_STORED // (1024 * 1024)) * 1024 * 1024

    @property
    def on(self):
        return bool(self.transport is not None and getattr(self.transport, "on", False)
                    and not self.opts.get("off"))

    def _interval(self, i):
        over = self.opts.get("intervals")            # tests may shorten them
        return (over or INTERVALS[self.ledger.mode()])[i] * 60

    # ---- the outbox ------------------------------------------------------------------------
    def queue(self, entry):
        box = _jload(self.outbox_path, [])
        box.append(entry)
        box = box[-300:]
        try:
            os.makedirs(self.base, exist_ok=True)
            _jdump(box, self.outbox_path)
        except Exception as e:
            log("outbox not saved:", e)
        if len(box) >= 150:
            self.flush(force=True)
        return f"queued-{len(box)}-{secrets.token_hex(3)}"

    def flush(self, force=False, state_pack=None, delete=()):
        """Sends the outbox (and a new pack's pointer) in one write. True when it went out (or had nothing)."""
        if not self.on:
            return False
        box = _jload(self.outbox_path, [])
        if not box and not state_pack:
            return True
        if not force and self.now() - self.ledger.d["last_flush"] < self._interval(0):
            return False
        try:
            first = True
            while first or box:
                part, rest = box[:100], box[100:]
                j = self.transport.batch(part, state_pack=state_pack if first else None,
                                         delete=delete if first else (), **self._lease_arg())
                self.ledger.count(adv=1, simple=1)
                if isinstance(j, dict) and j.get("lease_lost"):
                    self.lease_lost = j.get("lease") or True
                    self.S["lease_held"] = False
                    log("another machine holds this run now (desk lock):", _lease_text(j.get("lease")))
                    _jdump(rest, self.outbox_path)
                    return False
                box, first = rest, False
                _jdump(box, self.outbox_path)
            self.ledger.d["last_flush"] = self.now()
            self.ledger.save()
            return True
        except Exception as e:
            log("send to the desk failed (kept for the next try):", type(e).__name__, str(e)[:200])
            return False

    # ---- the run's lock: one machine at a time -------------------------------------------------
    lease_lost = None

    def _holder(self):
        h = self.S.get("lease_holder")
        if not h:
            h = self.S["lease_holder"] = f"{self.S.get('host') or 'colab'}-{secrets.token_hex(6)}"
        return h

    def _lease(self, run):
        ttl = int(3 * self._interval(0) / 60 + 30)    # outlives two missed sends
        return dict(holder=self._holder(), host=str(self.S.get("host") or "colab"), run=run, ttl_min=ttl)

    def _lease_arg(self):
        if not self.S.get("lease_held"):
            return {}
        return dict(lease=dict(self._lease(self.S.get("lease_run") or ""), gen=self.S.get("lease_gen") or 0))

    def acquire(self, run, force=False):
        """Takes the run's lock. True: ours; False: another machine holds it (self.lease_info says who);
        None: no lock on this desk (an older desk), so nothing to take."""
        self.lease_info = None
        if not self.on or not hasattr(self.transport, "lease"):
            return None
        ok, info = self.transport.lease("acquire", self._lease(run), force=force)
        self.lease_info = info
        if ok:
            self.S["lease_held"], self.S["lease_run"] = True, run
            self.S["lease_gen"] = int((info or {}).get("gen") or 0)
            self.lease_lost = None
            self.ledger.count(adv=1, simple=1)
        return ok

    def release(self):
        if not self.on or not self.S.get("lease_held") or not hasattr(self.transport, "lease"):
            return
        try:
            self.transport.lease("release", self._lease(self.S.get("lease_run") or ""))
            self.ledger.count(adv=1, simple=1)
        except Exception as e:
            log("lock not released (it runs out by itself):", type(e).__name__, str(e)[:160])
        self.S["lease_held"] = False

    # ---- packing ---------------------------------------------------------------------------
    def _sha(self, run_dir, rel):
        p = os.path.join(run_dir, rel)
        stt = os.stat(p)
        key = os.path.join(os.path.basename(run_dir), rel)
        c = self.ledger.d["hash_cache"].get(key)
        if c and c[0] == stt.st_size and c[1] == stt.st_mtime:
            return c[2]
        h = sha256_file(p)
        self.ledger.d["hash_cache"][key] = [stt.st_size, stt.st_mtime, h]
        if len(self.ledger.d["hash_cache"]) > 100:
            for k in list(self.ledger.d["hash_cache"])[:50]:
                self.ledger.d["hash_cache"].pop(k, None)
        return h

    def signature(self, run, st):
        return json.dumps([run, st.get("round"), st.get("current"), [p.get("round") for p in st.get("parked", [])],
                           [a.get("round") for a in st.get("audits", [])]])

    def pack(self, run, reason=""):
        """Uploads a pack of run `run` and moves the pointer to it. Returns the pack record or None."""
        run_dir = os.path.join(self.base, run)
        st = _jload(os.path.join(run_dir, "state.json"), None)
        if not st:
            return None
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp)
        try:
            big = {rel: self._sha(run_dir, rel) for rel in _needed_big(run_dir, st)}
            pinned_files = set().union(*[set(p.get("files", [])) for p in self.ledger.pinned()])
            new = sorted({s for s in big.values() if s not in self.ledger.d["uploaded"] and s not in pinned_files})
            gz = {}
            for rel, s in big.items():
                if s in new and s not in gz:
                    out = os.path.join(self.tmp, s + ".gz")
                    with open(os.path.join(run_dir, rel), "rb") as src, gzip.open(out, "wb", compresslevel=1) as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    gz[s] = out
            stamp = time.strftime("%Y%m%d%H%M%S", time.gmtime(self.now()))
            pack_path = f"state/packs/{stamp}-{secrets.token_hex(4)}.tar.gz"
            manifest = dict(format=1, run=run, run_dir=run_dir, created=utc_now(), round=st.get("round"),
                            current=st.get("current"), big=big, reason=reason,
                            ledger=dict(month=self.ledger.d.get("month"), simple=self.ledger.d.get("simple", 0) + 1,
                                        adv=self.ledger.d.get("adv", 0) + 2 * len(gz) + 3))   # code v38: with this pack
            local = os.path.join(self.tmp, "pack.tar.gz")
            with tarfile.open(local, "w:gz", compresslevel=6) as t:
                mp = os.path.join(self.tmp, "MANIFEST.json")
                _jdump(manifest, mp)
                t.add(mp, arcname="MANIFEST.json")
                for rel in _small_files(run_dir, st):
                    t.add(os.path.join(run_dir, rel), arcname="run/" + rel)
                for n in BASE_FILES:
                    if os.path.isfile(os.path.join(self.base, n)):
                        t.add(os.path.join(self.base, n), arcname="_base/" + n)
            size, pack_sha = os.path.getsize(local), sha256_file(local)
            sizes = {s: os.path.getsize(p) for s, p in gz.items()}
            if self.ledger.stored() + size + sum(sizes.values()) > self.max_stored + 200 * 1024 * 1024:
                raise IOError("the store would go past its free size; packing waits for the old files to be removed")
            items = [dict(path=f"state/files/{s}.gz", method="put", size=sizes[s]) for s in sorted(gz)]
            items.append(dict(path=pack_path, method="put", size=size))
            urls = self.transport.sign(items)
            self.ledger.count(adv=len(items))
            for it, url, src in zip(items, urls, [gz[s] for s in sorted(gz)] + [local]):
                self.transport.put(url, src)
                self.ledger.count(adv=1)
                if it["path"].startswith("state/files/"):
                    s = it["path"][len("state/files/"):-3]
                    self.ledger.d["uploaded"][s] = it["size"]
            self.ledger.save()
            rec = dict(path=pack_path, sha256=pack_sha, size=size, seq=len(self.ledger.d["packs"]) + 1, run=run,
                       round=st.get("round") or 0, created=manifest["created"])
            # keep the newest two packs, or only this one if two would not fit; delete what nothing names
            packs = self.ledger.d["packs"] + [dict(rec, files=sorted(set(big.values())))]
            keep = packs[-2:]
            names = lambda ps: set().union(*[set(p.get("files", [])) for p in ps])
            pin_size = sum(p.get("size", 0) + sum((p.get("file_sizes") or {}).values()) for p in self.ledger.pinned())
            if (sum(p["size"] for p in keep) + sum(self.ledger.d["uploaded"].get(s, 0) for s in names(keep))
                    + pin_size > self.max_stored):
                keep = packs[-1:]
            gone = [p["path"] for p in packs if p not in keep]
            gone_files = [s for s in self.ledger.d["uploaded"] if s not in names(keep) and s not in pinned_files]
            delete = gone + [f"state/files/{s}.gz" for s in gone_files]
            if not self.flush(force=True, state_pack=rec, delete=delete):
                return None
            self.ledger.d["packs"] = keep
            for s in gone_files:
                self.ledger.d["uploaded"].pop(s, None)
            self.ledger.d["last_pack"] = self.now()
            self.ledger.d["packed_sig"] = self.signature(run, st)
            self.ledger.save()
            log(f"saved run {run} (round {rec['round']}) to the desk's store: pack {size // 1024} KB, "
                f"{len(gz)} new large file(s) {sum(sizes.values()) // (1024 * 1024)} MB; stored now "
                f"{self.ledger.stored() // (1024 * 1024)} MB; writes this month {self.ledger.d['adv']}.")
            return rec
        except Exception as e:
            log("saving the run to the desk's store failed (the loop goes on; tried again later):",
                type(e).__name__, str(e)[:240])
            return None
        finally:
            shutil.rmtree(self.tmp, ignore_errors=True)

    def pin_run(self, run):
        """Code v36: keeps the newest pack of `run` for good: it and its large files are never deleted, and they
        count in the store's size. Returns the pinned record, or None when the ledger has no pack of that run."""
        pins = self.ledger.pinned()
        rec = next((p for p in reversed(self.ledger.d["packs"]) if p.get("run") == run), None)
        if rec is None:
            return next((p for p in reversed(pins) if p.get("run") == run), None)
        if any(p.get("path") == rec["path"] for p in pins):
            return rec
        sizes = {s: self.ledger.d["uploaded"].get(s, 0) for s in rec.get("files", [])}
        pins.append(dict(rec, file_sizes=sizes, pinned=utc_now()))
        _jdump(pins, os.path.join(self.base, PINNED))
        self.ledger.d["packs"] = [p for p in self.ledger.d["packs"] if p.get("path") != rec["path"]]
        others = set().union(*[set(p.get("files", [])) for p in self.ledger.d["packs"]])
        for s in sizes:
            if s not in others:
                self.ledger.d["uploaded"].pop(s, None)
        self.ledger.save()
        log(f"kept run {run}'s saved state for good (round {rec.get('round')}): it is never deleted from the store")
        return rec

    def _a_moved(self, run, st):
        """True when A is now another version than in the newest pack of this run (a promotion or a revert).
        Losing a machine then costs at most the rounds since, never a kept improvement."""
        try:
            sig = json.loads(self.ledger.d.get("packed_sig") or "null")
        except ValueError:
            return False
        return bool(sig) and sig[0] == run and st.get("current") != sig[2]

    def _round_gap(self):
        """Seconds after the last pack before a finished round is saved, or None (code v38)."""
        if "round_pack_min" in self.opts:            # tests may set it
            v = self.opts["round_pack_min"]
            return None if v is None else float(v) * 60
        v = ROUND_PACK.get(self.ledger.mode())
        return None if v is None else v * 60

    def _packed_round(self, run):
        try:
            sig = json.loads(self.ledger.d.get("packed_sig") or "null")
        except ValueError:
            return -1
        return int(sig[1] or 0) if sig and sig[0] == run else -1

    # ---- at every round boundary -----------------------------------------------------------
    def boundary(self, run):
        """Prune the local cache, then pack and send as the schedule and the budget allow. Never raises."""
        try:
            prune_local(os.path.join(self.base, run))
        except Exception as e:
            log("pruning skipped:", type(e).__name__, str(e)[:160])
        if not self.on:
            return None
        try:
            st = _jload(os.path.join(self.base, run, "state.json"), None)
            if not st:
                return self.flush()
            last = self.ledger.d["packs"][-1] if self.ledger.d["packs"] else None
            sig = self.signature(run, st)
            since = self.now() - self.ledger.d["last_pack"]
            new_parked = bool(st.get("parked")) and sig != self.ledger.d.get("packed_sig")
            a_moved = self._a_moved(run, st)           # a promotion (or a revert): save it now, whatever the schedule
            forced = last is None or a_moved or ((last.get("run") != run or new_parked) and since >= 30 * 60)
            due = since >= self._interval(1) and sig != self.ledger.d.get("packed_sig")
            gap = self._round_gap()
            round_done = (gap is not None and since >= gap and sig != self.ledger.d.get("packed_sig")
                          and int(st.get("round") or 0) > self._packed_round(run))
            if forced or due or round_done:
                if self.pack(run, reason="first pack" if last is None else "new run" if last.get("run") != run
                             else "A changed" if a_moved else "a waiting question" if new_parked
                             else "scheduled" if due else "round finished"):
                    return "packed"
            return "flushed" if self.flush() else None
        except Exception as e:
            log("boundary step skipped:", type(e).__name__, str(e)[:200])
            return None

    # ---- restoring on a fresh machine ------------------------------------------------------
    def restore(self):
        """When the newest pack is ahead of the local disk, bring it down. Returns a short note or None."""
        if not self.on or on_drive(self.base):      # a Drive folder is the human's own copy: never replaced here
            return None
        try:
            sp = self.transport.latest()
        except Exception as e:
            log("could not read the saved state's pointer:", str(e)[:160])
            return None
        if not sp or not isinstance(sp, dict) or not sp.get("path"):
            return None
        run = sp.get("run") or ""
        if not re.match(r"^[A-Za-z0-9_.-]+$", run):
            return None
        local = _jload(os.path.join(self.base, run, "state.json"), None) if run else None
        if local and int(local.get("round", 0)) >= int(sp.get("round", 0)):
            return None
        stage = os.path.join(self.base, ".cloud_restore")
        shutil.rmtree(stage, ignore_errors=True)
        os.makedirs(stage)
        try:
            spent = 1
            tar = os.path.join(stage, "pack.tar.gz")
            [url] = self.transport.sign([dict(path=sp["path"], method="get")])
            self.ledger.count(adv=1, simple=1)
            self.transport.get(url, tar)
            if sp.get("sha256") and sha256_file(tar) != sp["sha256"]:
                raise IOError("the pack's hash does not match its pointer")
            tree = os.path.join(stage, "x")
            _safe_extract(tar, tree)
            os.remove(tar)
            man = _jload(os.path.join(tree, "MANIFEST.json"), None)
            if not man or man.get("format") != 1 or man.get("run") != run:
                raise IOError("the pack's manifest is missing or names another run")
            rdir = os.path.join(tree, "run")
            big = man.get("big") or {}
            shas = sorted(set(big.values()))
            if shas:
                urls = self.transport.sign([dict(path=f"state/files/{s}.gz", method="get") for s in shas])
                self.ledger.count(adv=len(shas), simple=len(shas))
                spent += len(shas)
                for s, url in zip(shas, urls):
                    gzp = os.path.join(stage, s + ".gz")
                    self.transport.get(url, gzp)
                    first = None
                    for rel in [r for r, h in big.items() if h == s]:
                        dst = os.path.join(rdir, rel)
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        if first:
                            shutil.copyfile(first, dst)
                        else:
                            with gzip.open(gzp, "rb") as src, open(dst, "wb") as out:
                                shutil.copyfileobj(src, out, 1 << 20)
                            if sha256_file(dst) != s:
                                raise IOError(f"a large file's hash does not match: {rel}")
                            first = dst
                    os.remove(gzp)
            dest = os.path.join(self.base, run)
            stp = os.path.join(rdir, "state.json")
            _jdump(_rewrite_paths(_jload(stp, {}), man.get("run_dir", ""), dest), stp)
            if os.path.isdir(dest):
                shutil.move(dest, os.path.join(self.base, f".replaced-{run}-{int(self.now())}"))
            shutil.move(rdir, dest)
            for n in BASE_FILES:
                src = os.path.join(tree, "_base", n)
                if os.path.isfile(src):
                    shutil.copyfile(src, os.path.join(self.base, n))
            for d in os.listdir(self.base):
                if d.startswith(".replaced-"):
                    shutil.rmtree(os.path.join(self.base, d), ignore_errors=True)
            self.ledger.d["packs"] = self.ledger.d["packs"] or [dict(sp, files=shas)]
            for s in shas:
                self.ledger.d["uploaded"].setdefault(s, 0)
            self.ledger.d["packed_sig"] = self.signature(run, _jload(os.path.join(dest, "state.json"), {}))
            self.ledger.d["last_pack"] = self.now()
            lg = man.get("ledger") or {}               # code v38: the month's writes so far, from the last machine
            self.ledger._roll()
            if lg.get("month") == self.ledger.d.get("month"):
                for k, extra in (("adv", spent), ("simple", spent)):
                    try:
                        self.ledger.d[k] = max(int(self.ledger.d.get(k, 0)), int(lg.get(k) or 0) + extra)
                    except (TypeError, ValueError):
                        pass
            self.ledger.save()
            note = f"restored run {run} at round {man.get('round')} (A = v{man.get('current')}) from the desk's store"
            log(note)
            return note
        except Exception as e:
            log("restoring from the desk's store failed (starting from the local disk):", type(e).__name__,
                str(e)[:240])
            return None
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def _lease_text(L):
    if not isinstance(L, dict):
        return "another machine (it has let go of the lock since)"
    return f"{L.get('host') or '?'} ({L.get('holder') or '?'}) until {L.get('expires') or '?'}"


def on_drive(path):
    """True for a folder on a mounted Google Drive: the human's own files, which this code never deletes."""
    p = os.path.realpath(path)
    return p.startswith("/content/drive/") or p == "/content/drive" or "/MyDrive/" in p


def prune_local(run_dir, keep_versions=5):
    """The local disk is a cache: closed rounds' candidate adapters go (unless waiting for an answer), and only the
    newest few versions keep their adapter, with A, its audit parent and v000. The pack keeps what a resume needs.
    A run folder on Google Drive is left alone: nothing there is deleted without the human's yes."""
    if on_drive(run_dir):
        return 0
    st = _jload(os.path.join(run_dir, "state.json"), None)
    if not st:
        return 0
    freed = 0
    parked = {os.path.normpath(p.get("cand_dir") or "") for p in st.get("parked", [])}
    rd = os.path.join(run_dir, "rounds")
    for n in os.listdir(rd) if os.path.isdir(rd) else []:
        m = re.match(r"^r(\d+)$", n)
        if not m or int(m.group(1)) > int(st.get("round", 0)):
            continue
        for root, _, files in os.walk(os.path.join(rd, n)):
            if os.path.normpath(root) in parked:
                continue
            for f in files:
                if f.endswith(".safetensors"):
                    p = os.path.join(root, f)
                    freed += os.path.getsize(p)
                    os.remove(p)
    ad = os.path.join(run_dir, "archive")
    vs = sorted(int(n[1:]) for n in (os.listdir(ad) if os.path.isdir(ad) else []) if re.match(r"^v\d+$", n))
    keep = set(vs[-keep_versions:]) | {0, st.get("current")}
    keep |= {a.get("parent") for a in st.get("audits", [])} | {p.get("base_version") for p in st.get("parked", [])}
    for v in vs:
        p = os.path.join(ad, f"v{v:03d}", "adapter.safetensors")
        if v not in keep and os.path.isfile(p):
            freed += os.path.getsize(p)
            os.remove(p)
    if freed >= 1024 * 1024:
        log(f"freed {freed // (1024 * 1024)} MB of local disk (old candidates and versions; A and the judge stay)")
    return freed
