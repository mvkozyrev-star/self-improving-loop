"""No desk at all: a parked case is answered from the notebook, and a manual revert works."""
import os, sys, shutil, json
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dry_run_paths_lib as L
from loop import core as C
run_dir = "/tmp/dry_offline"; shutil.rmtree(run_dir, ignore_errors=True)
cfg = C.Config(run_dir=run_dir, run_name="off", preset="tiny", desk_token="", audit_rate=0.0,
               schedule=["procedure", "method"])
loop = C.Loop(cfg, L.Fake())
L.Fake.judge_says = "unsure"          # the judge asks the human; with no desk the case is parked
r = loop.round(); print(r); assert r["outcome"] == "waiting for your answer"
L.Fake.judge_says = "accept"
C.answer_here(cfg, 1, "accept", "fine")
print(loop.round())
st = json.load(open(os.path.join(run_dir, "state.json")))
assert st["latest_version"] == 2 and not st["parked"], st
C.revert_to(cfg, 1); assert json.load(open(os.path.join(run_dir, "state.json")))["current"] == 1
print("OFFLINE OK")
