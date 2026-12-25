"""Adapter swaps on a tiny model: the zero adapter (judge) gives the base model's output,
training changes the adapter, and loading the judge adapter back restores the base exactly."""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loop import core as C
cfg = C.Config(run_dir="/tmp/x", preset="tiny", lr=5e-3)
e = C.HFEngine(cfg, sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny_model")
ids = e._tok()(e.chat_text([{"role": "user", "content": "Problem: 2+2"}]), return_tensors="pt", add_special_tokens=False)["input_ids"]
def logits():
    with torch.no_grad(): return e.model(input_ids=ids).logits
e.save_adapter("/tmp/judge.safetensors")
with e.model.disable_adapter(): base = logits()
assert torch.allclose(logits(), base), "zero adapter must equal the base model"
ex = [([{"role": "system", "content": "s"}, {"role": "user", "content": "Problem: 2+2"}], "4\nANSWER: 4")] * 6
info = e.train(ex, cfg, "/tmp/out"); print("train:", info)
assert info["last_loss"] < info["first_loss"]
assert not torch.allclose(logits(), base), "training must change the adapter"
e.save_adapter("/tmp/b.safetensors")
e.load_adapter("/tmp/judge.safetensors"); assert torch.allclose(logits(), base), "judge adapter restores base"
e.load_adapter("/tmp/b.safetensors"); assert not torch.allclose(logits(), base)
# A new run that starts from a trained A still gets the plain base model as its judge.
e.save_zero_adapter("/tmp/judge_from_trained.safetensors")
e.load_adapter("/tmp/judge_from_trained.safetensors"); assert torch.allclose(logits(), base), "zero adapter from a trained A = base"
e.load_adapter("/tmp/b.safetensors")
print("ADAPTERS OK")

# Criterion 2: making the adapter smaller. At the rank it actually uses, compression must change nothing;
# at a lower rank it is the best approximation; the file shrinks; and the spare slots can still train.
full = e.adapter_info("/tmp/b.safetensors"); print("trained adapter:", full)
assert full["used_rank"] >= 1 and full["stored_rank"] == cfg.lora_r
e.load_adapter("/tmp/b.safetensors"); trained = logits()
e.compress_adapter("/tmp/b.safetensors", "/tmp/b_exact.safetensors", full["used_rank"])
exact = e.adapter_info("/tmp/b_exact.safetensors"); print("compressed at used rank:", exact)
e.load_adapter("/tmp/b_exact.safetensors")
assert torch.allclose(logits(), trained, atol=1e-4), "compressing at the used rank must not change the model"
assert exact["bytes"] < full["bytes"] or full["used_rank"] == cfg.lora_r
e.compress_adapter("/tmp/b.safetensors", "/tmp/b_r1.safetensors", 1)
small = e.adapter_info("/tmp/b_r1.safetensors"); print("compressed to rank 1:", small)
assert small["stored_rank"] == 1 and small["bytes"] < full["bytes"] and small["used_rank"] <= 1
e.load_adapter("/tmp/b_r1.safetensors")
d_small = (logits() - trained).abs().max().item(); d_base = (base - trained).abs().max().item()
print(f"rank-1 copy: max logit change {d_small:.4g} vs {d_base:.4g} for dropping the adapter")
assert d_small <= d_base + 1e-6, "a lower-rank copy must sit closer to the trained adapter than no adapter"
info2 = e.train(ex, cfg, "/tmp/out2"); print("training after compression:", info2)
assert info2["last_loss"] <= info2["first_loss"]
e.save_adapter("/tmp/b_regrown.safetensors")
print("regrown:", e.adapter_info("/tmp/b_regrown.safetensors"))
e.load_adapter("/tmp/judge.safetensors"); assert torch.allclose(logits(), base), "judge adapter still restores base"
print("COMPRESSION OK")
