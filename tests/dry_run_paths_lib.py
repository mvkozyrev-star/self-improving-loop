"""Scripted stand-in model shared by the path tests: it reads the true answers from the task generator
(test only) and spends fewer tokens when it has a method card, a FAST harness or trained weights."""
import os, sys, shutil, json, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["NO_PROXY"] = "127.0.0.1"
from loop import core as C, tasks as T

ANS = {}
_raw = T._raw_items
def recording(*a, **k):
    out = _raw(*a, **k)
    for x in out: ANS[x["q"]] = x["answer"]
    return out
T._raw_items = recording

class Fake(C.BaseEngine):
    judge_says = "accept"
    # A fake adapter is JSON: skill (trained or not) and rank (16 slots; a shrink lowers it).
    # Below rank 2 the skill is lost, so the loop's capability check has something to catch.
    def __init__(self): self.skill, self.rank = 0, 16
    def save_adapter(self, path): json.dump({"skill": self.skill, "rank": 16}, open(path, "w"))
    def save_zero_adapter(self, path): json.dump({"skill": 0, "rank": 16}, open(path, "w"))
    def load_adapter(self, path):
        d = json.load(open(path)); self.skill, self.rank = d["skill"], d.get("rank", 16); self.current = path
    def train(self, examples, cfg, out_dir): self.skill += 1; self.rank = 16; return dict(steps=len(examples))
    def adapter_info(self, path):
        d = json.load(open(path)); r = d.get("rank", 16)
        return dict(bytes=1000 * r + 50, stored_rank=r, used_rank=r if d["skill"] else 0, params=100 * r)
    def compress_adapter(self, src, dst, rank):
        d = json.load(open(src)); json.dump({"skill": d["skill"], "rank": rank}, open(dst, "w")); return dst
    def adapter_dtype(self, path): return json.load(open(path)).get("dtype", "float32")
    def cast_adapter(self, src, dst, dtype="float16"):
        d = json.load(open(src)); d["dtype"] = dtype; json.dump(d, open(dst, "w")); return dst
    def generate(self, chats, max_new_tokens, temperature=0.0, batch=8):
        out = []
        for ch in chats:
            sys_ = ch[0]["content"] if ch[0]["role"] == "system" else ""
            user = ch[-1]["content"]
            if sys_.startswith("You are the JUDGE"):
                assert "{TASK_LIST}" not in sys_ and "day_of_week" in sys_
                text = json.dumps(dict(verdict=Fake.judge_says, reusable_method=True, reason="scripted"))
            elif "Problem: " in user:
                q = user.split("Problem: ", 1)[1]
                n = 100
                if "Method for this kind" in user: n = 50
                if "Be FAST" in sys_: n = min(n, 60)
                if self.skill and self.rank >= 2: n = min(n, 70)
                text = "work " * (n - 2) + f"\nANSWER: {ANS[q]}"
            elif "Reply with JSON only" in user:
                text = json.dumps(dict(which="method_instr", why="scripted", text=(
                    "Study the attempts and write a short general procedure for {about}, preferring a known "
                    "algorithm or shortcut over trial and error, and never copying numbers from examples.")))
            elif "METHOD CARD" in user:
                text = "Use the standard algorithm for this type, step by step, and check the result once before answering."
            elif "system prompt" in user:
                text = "Be FAST. Use the shortest correct method you know. End with exactly one line: ANSWER: <answer>"
            else:
                text = "A short general answer to the probe question."
            out.append(dict(text=text, tokens=len(text.split()), secs=0.01))
        return out

