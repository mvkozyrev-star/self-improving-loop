"""Exercises every decision path of the loop with a scripted stand-in model (no GPU, no weights):
kept alone or audited, report-then-act, a question that waits for the answer (also across a restart), a procedure change measured by its first use and decided by the judge, judge and numbers disagreeing,
audit revert, and stop. Behaviour is scripted so each path is reached on purpose."""
import os, sys, shutil, json, threading, time
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["NO_PROXY"] = "127.0.0.1"
from dry_run_paths_lib import Fake, C, T
from mock_desk import Desk

def answer_soon(desk, decision, delay=0.3):
    def go():
        time.sleep(delay)
        for i in desk.waiting(): desk.answers[i] = dict(id=i, decision=decision, note="scripted human")
    threading.Thread(target=go, daemon=True).start()

run_dir = "/tmp/dry_paths"
shutil.rmtree(run_dir, ignore_errors=True)
desk = Desk()
cfg = C.Config(run_dir=run_dir, run_name="paths", preset="tiny", desk_url=desk.url, desk_token=desk.loop,
               wait_minutes=None, poll_seconds=0.2, audit_rate=0.0,
               schedule=["method", "weights", "harness", "procedure", "procedure", "method", "method", "method", "method"])
loop = C.Loop(cfg, Fake())
st = lambda: json.load(open(os.path.join(run_dir, "state.json")))

r = loop.round(); print(r); assert r["tier"] == "alone" and st()["current"] == 1          # method kept alone
r = loop.round(); print(r); assert r["tier"] == "report_then_act" and st()["current"] == 2  # weights: report then act
Fake.judge_says = "unsure"
r = loop.round(); print(r)                                                                  # judge unsure: asks the human
assert r["outcome"] == "waiting for your answer" and st()["parked"] and st()["current"] == 2
assert st()["round"] == 3                       # saved before any wait: a disconnect resumes at round 4, never repeats 3
# a fresh Loop (as after a disconnect and "run all") sees the same run and the same open question
loop = C.Loop(cfg, Fake()); assert st()["parked"]
Fake.judge_says = "accept"; answer_soon(desk, "accept", delay=0.5)
r = loop.round(); print(r)                      # waits for the answer first (the only pause), applies it, goes on
s = st(); assert not s["parked"] and s["round"] == 4
prop = json.load(open(os.path.join(run_dir, "rounds", "r004", "proposal.json")))
assert prop["kind"] == "procedure" and prop.get("trial", {}).get("kind") == "method", prop   # measured by its first use
assert r["outcome"].startswith("promoted") and r["tier"] == "alone", r                    # judge decided it alone
Fake.judge_says = "reject"
r = loop.round(); print(r)                                                                  # judge and numbers disagree
assert r["tier"] == "wait" and st()["parked"]
assert "disagree" in json.dumps(st()["round_log"][-1]) or "disagree" in open(os.path.join(run_dir, "rounds", "r005", "report.md")).read()
Fake.judge_says = "accept"; answer_soon(desk, "reject", delay=0.5)
cfg.audit_rate = 1.0
r = loop.round(); print(r)                                                                  # answer applied, then an audit
s = st(); assert not s["parked"] and r["tier"] == "audit" and s["audits"]
audited = s["audits"][-1]
for i in desk.waiting(): desk.answers[i] = dict(id=i, decision="revert", note="audit says no")
cfg.audit_rate = 0.0
r = loop.round(); print(r)                                                                  # audit revert happens first
s = st(); print("current after revert + new round:", s["current"], "audited was", audited)
assert not s["audits"]
# stop: the next question is answered with stop while the loop waits
Fake.judge_says = "unsure"
r = loop.round(); print(r); assert r["outcome"] == "waiting for your answer"
answer_soon(desk, "stop", delay=0.5)
assert loop.round() is None and os.path.exists(os.path.join(run_dir, "STOP")) and loop.round() is None
C.status(cfg)
kinds = [v["kind"] for v in desk.items.values()]
print("desk items by kind:", {k: kinds.count(k) for k in set(kinds)})
print("progress reports:", len(desk.progress))
for pr in desk.progress: print("----\n" + pr["summary"])
assert len(desk.progress) >= 7 and all("Finished step:" in pr["summary"] and "Next step:" in pr["summary"]
                                        and "Check:" in pr["summary"] for pr in desk.progress)
assert not any(pr["needs_answer"] for pr in desk.items.values() if pr.get("kind") == "progress")
assert any("reverted v" in pr["summary"] for pr in desk.progress)          # the audit revert got its own report
assert any("you accepted" in pr["summary"] for pr in desk.progress)        # the accept got its own report
assert any("you answered 'reject'" in pr["summary"] for pr in desk.progress)
assert "stop" in desk.progress[-1]["summary"].lower()
print("PATHS OK")
