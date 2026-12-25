"""The size-reduction step (criterion 2) and the capability check (criterion 1) with the scripted model:
the adapter's rank is halved while skills hold, a cut that loses a skill is re-tested and rejected,
and with no trained adapter the answer-length limit is tightened until nothing is left to shrink."""
import os, sys, shutil, json
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["NO_PROXY"] = "127.0.0.1"
from dry_run_paths_lib import Fake, C, T
from mock_desk import Desk

desk = Desk()
def make(name, schedule):
    run_dir = f"/tmp/dry_shrink_{name}"
    shutil.rmtree(run_dir, ignore_errors=True)
    cfg = C.Config(run_dir=run_dir, run_name=name, preset="quick", desk_url=desk.url, desk_token=desk.loop,
                   wait_minutes=0.02, poll_seconds=0.2, audit_rate=0.0, schedule=schedule)
    return C.Loop(cfg, Fake()), (lambda: json.load(open(os.path.join(run_dir, "state.json")))), run_dir

loop, st, d = make("rank", ["weights", "shrink", "shrink", "shrink", "shrink"])
Fake.judge_says = "accept"
r = loop.round(); print(r); assert st()["current"] == 1                                   # trained: rank 16
for want in (8, 4, 2):
    r = loop.round(); print(r); assert r["outcome"].startswith("promoted"), r
    v = st()["current"]
    info = loop.E.adapter_info(os.path.join(d, "archive", f"v{v:03d}", "adapter.safetensors"))
    assert info["stored_rank"] == want, info
r = loop.round(); print(r)                                                                # 2 -> 1 loses the skill
assert r["tier"] == "reject" and st()["current"] == 4, r
bench_b = json.load(open(os.path.join(d, "rounds", "r005", "bench_B.json")))
n_first = len(loop.bench_items("analog_scaling", 5))
assert len(bench_b["records"]) > n_first, "the drop must be re-tested on extra problems"
rep = open(os.path.join(d, "rounds", "r005", "report.md")).read()
assert "re-tested" in rep and "Criterion 1" in rep and "Criterion 2" in rep
print(rep[:1500])

loop, st, d = make("limit", ["shrink"])
r = loop.round(); print(r); assert r["outcome"].startswith("promoted")
v = st()["current"]; h = json.load(open(os.path.join(d, "archive", f"v{v:03d}", "harness.json")))
assert h["max_new_tokens"] == 125, h                                                     # 1.25 x the 100-token answers
r = loop.round(); print(r)                                                                # nothing left to shrink:
rnd = st()["round"]                                       # since code v27 that slot goes to a weights change instead
prop = json.load(open(os.path.join(d, "rounds", f"r{rnd:03d}", "proposal.json")))
assert prop["kind"] == "weights" and "nothing was left to shrink" in prop["text"], prop
print("SHRINK OK")
