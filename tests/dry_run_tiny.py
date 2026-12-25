"""Dry run on CPU: a tiny random model runs real rounds end to end against a mock desk.
It can't solve anything, so changes should be rejected; the point is that every step runs."""
import os, sys, shutil, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["NO_PROXY"] = "127.0.0.1"
from loop import core as C
from mock_desk import Desk

run_dir = "/tmp/dry_tiny"
shutil.rmtree(run_dir, ignore_errors=True)
desk = Desk()
cfg = C.Config(run_dir=run_dir, run_name="dry", preset="tiny", desk_url=desk.url, desk_token=desk.loop,
               wait_minutes=0.02, poll_seconds=0.2, schedule=["method", "weights", "harness", "procedure"])
eng = C.HFEngine(cfg, sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny_model")
loop = C.Loop(cfg, eng)
for _ in range(4):
    print(loop.round())
C.status(cfg)
print("desk items:", [(v["kind"], v["title"]) for v in desk.items.values()])
st = json.load(open(os.path.join(run_dir, "state.json")))
assert st["round"] == 4
assert os.path.exists(os.path.join(run_dir, "rounds", "r003", "bench_A.json"))
# fresh problems: round 1 and round 2 test sets differ, and none is in A's train/dev pools
from loop import tasks as T
b1 = {r["q"] for r in json.load(open(os.path.join(run_dir, "rounds", "r001", "bench_A.json")))["records"]}
b2 = {r["q"] for r in json.load(open(os.path.join(run_dir, "rounds", "r003", "bench_A.json")))["records"]}
print("round1 vs round3 overlap:", len(b1 & b2), "of", len(b1))
seen = set().union(*[T.seen_by_a(t) for t in T.TASKS])
print("overlap with A's own problems:", len(b1 & seen), len(b2 & seen))
assert not (b1 & seen) and not (b2 & seen)
# criterion 2 on real tensors: give A a trained adapter, then a shrink round compresses it inside the loop
cur = loop.S.read_version(st["current"])
eng.load_adapter(cur["adapter"])
eng.train([([{"role": "system", "content": "s"}, {"role": "user", "content": "Problem: 2+2"}], "4\nANSWER: 4")] * 4,
          cfg, "/tmp/dry_tiny_train")
eng.save_adapter(cur["adapter"])
cfg.schedule = ["shrink"]
print(loop.round())
prop = json.load(open(os.path.join(run_dir, "rounds", "r005", "proposal.json")))
print("shrink proposal:", prop.get("text"))
assert prop["what"] == "adapter" and prop["rank"] < cfg.lora_r
b_info = eng.adapter_info(os.path.join(run_dir, "rounds", "r005", "B", "adapter.safetensors"))
print("B adapter:", b_info)
assert b_info["stored_rank"] == prop["rank"]
fp = json.load(open(os.path.join(run_dir, "rounds", "r005", "bench_B.json")))["footprint"]
print("B footprint:", fp)
assert fp["stored_rank"] == prop["rank"] and fp["max_new_tokens"] == cfg.p("max_new_tokens")
print("DRY RUN OK")
