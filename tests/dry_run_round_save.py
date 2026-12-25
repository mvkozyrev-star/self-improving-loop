"""Code v38: a session that ends without warning (Colab's free GPU time running out) loses at most the round under
way. Machine 1 runs 4 rounds against the mock desk with the real schedule (no test overrides) and stops; machine 2
starts on an empty disk, restores, and must go on from round 4, not redo rounds already finished.
With CODE=old (the v37 cloud.py) the same session saves only its first pack, as happened on Colab Dec 18-22."""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
os.environ["NO_PROXY"] = "127.0.0.1"
from mock_desk import Desk
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "loop")
W = "/tmp/v38test/w"
shutil.rmtree(W, ignore_errors=True)
CODE = os.path.join(W, "code")
shutil.copytree(src, os.path.join(CODE, "loop"), ignore=shutil.ignore_patterns("__pycache__", "BUNDLE.json"))
for n in ("core.py", "tasks.py", "runner.py", "selftest.py", "__init__.py", "judge_instructions.md"):
    shutil.copyfile(os.path.join(REPO, "loop", n), os.path.join(CODE, "loop", n))   # only cloud.py may differ
sys.path.insert(0, CODE)
from loop import runner as R, selftest as ST, cloud as K
desk = Desk()
eng = ST.Fake()
S = dict(base=os.path.join(W, "m1"), run_name="r1", preset="tiny", desk_url=desk.url, desk_token=desk.loop,
         code_dir=CODE, retry_seconds=0, max_rounds=4, selftest_timeout=300,
         cfg=dict(poll_seconds=0.2, audit_rate=0.0, schedule=["method", "weights", "harness"]))
assert R.run_forever(S, eng) == "max_rounds"
st1 = json.load(open(os.path.join(S["base"], "r1", "state.json")))
print("machine 1 finished round", st1["round"], "A = v%s;" % st1["current"], "saved pointer at round",
      desk.state_pack and desk.state_pack["round"], "; packs in the store:",
      len([p for p in desk.blobs if p.startswith("state/packs/")]))
saved = desk.state_pack["round"]
# machine 1 is gone without warning; machine 2 starts on an empty disk
S2 = dict(S, base=os.path.join(W, "m2"), max_rounds=1)
assert R.run_forever(S2, eng) == "max_rounds"
st2 = json.load(open(os.path.join(S2["base"], "r1", "state.json")))
print("machine 2 restored round", saved, "and finished round", st2["round"])
if "old" in sys.argv[2:]:
    print("OLD CODE: rounds redone after the restart:", st1["round"] - saved)
else:
    assert saved == st1["round"] - 1, "every finished round but the last one under way must be in the store"
    assert st2["round"] == st1["round"], "machine 2 must go on, not redo finished rounds"
    led = json.load(open(os.path.join(S2["base"], K.LEDGER)))
    print("machine 2's ledger: writes this month", led["adv"], "mode", K.Ledger(S2["base"]).mode())
    print("ROUND SAVE V38 OK")
