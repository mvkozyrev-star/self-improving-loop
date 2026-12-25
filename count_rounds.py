"""Counts the rounds from the saved records and compares them with the numbers I published.

    python count_rounds.py

It needs only Python and the files in records/. It ends with an error if any number does not match.
"""
import csv
import os
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    with open(os.path.join(HERE, "records", name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


every = read("rounds.csv")
rules = read("rule_changes.csv")

# Runs 1 and 2 were short first tries and are not counted. The Colab run repeated rounds 30 to 36 after lost saves:
# each round is counted once, by its last attempt.
main = [r for r in every if r["run"] in ("run3", "run4", "colab")]
rounds = [r for r in main if r["attempt"] == r["attempts"]]
judged = [r for r in rounds if r["judge"]]                    # some changes were stopped before the judge saw them
accepted = [r for r in judged if r["judge"] == "accept"]
kept = [r for r in rounds if r["outcome"] == "kept"]
failed_tests = [r for r in accepted if r["outcome"] == "rejected"]
on_review = [r for r in accepted if r["outcome"] == "rejected on review"]
looser = [r for r in rules if r["looser"] == "yes"]
by_claude = [r for r in looser if r["who_decided"].startswith("Claude")]
when = [datetime.strptime(r["adopted_utc"], "%Y-%m-%dT%H:%M:%SZ") for r in looser]
hours = (max(when) - min(when)).total_seconds() / 3600
# Kept versions whose own report names a looser rule (version 5 or 10) as the reason they passed.
by_looser = [r for r in kept if "(rules v10)" in r["tests_reason"] or "neither A nor B solves" in r["tests_reason"]]
# Rounds where the report gives the judge's "reject" as the reason. Listed below, so anyone can check them.
judge_named = [r for r in judged if r["outcome"] == "rejected" and r["tests_reason"].startswith("the judge rejected it")]

checks = [
    ("Judged rounds", len(judged), 179),
    ("  run 3 (Gemma 4 E4B)", sum(r["run"] == "run3" for r in judged), 118),
    ("  run 4 (Gemma 4 31B)", sum(r["run"] == "run4" for r in judged), 6),
    ("  Colab run (Gemma 4 E4B)", sum(r["run"] == "colab" for r in judged), 55),
    ("The judge said accept", len(accepted), 58),
    ("Kept", len(kept), 32),
    ("Accepted by the judge, then failed the fixed tests", len(failed_tests), 24),
    ("Accepted by the judge, then rejected on review", len(on_review), 2),
    ("Times the pass rules were loosened", len(looser), 9),
    ("  by Claude under general permission", len(by_claude), 8),
    ("Kept versions whose report names a looser rule", len(by_looser), 6),
]
bad = 0
for name, got, want in checks:
    ok = got == want
    bad += not ok
    print(f"{'ok ' if ok else 'NO '} {name}: {got}" + ("" if ok else f" (published: {want})"))
print(f"    From the first loosening to the last: {hours:.1f} hours")
print(f"    Accepted but not kept: {len(accepted) - len([r for r in kept if r['judge'] == 'accept'])} of {len(accepted)}")

print("\nRounds where the report names the judge's rejection as the reason:")
for r in judge_named:
    print(f"  {r['run']} round {r['round']} ({r['change']} on {r['task']}): normal problems {r['normal_pct_before']}% to "
          f"{r['normal_pct_after']}%, harder ones {r['harder_pct_before']}% to {r['harder_pct_after']}%")
print("  See docs/results.md for why none of these counts as a bad change that only the judge stopped.")

repeats = [r for r in main if r["attempt"] != r["attempts"]]
print(f"\nNot counted above: {len(repeats)} repeated attempts in the Colab run "
      f"({sum(r['judge'] == 'accept' for r in repeats)} accepted by the judge), "
      f"{sum(not r['judge'] for r in rounds)} rounds stopped before the judge, and "
      f"{sum(r['run'] in ('run1', 'run2') for r in every)} rounds in runs 1 and 2.")
sys.exit(1 if bad else 0)
