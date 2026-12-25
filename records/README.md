# The records

These files come from the loop's own saved reports. Nothing was rewritten. Internal ids, server addresses and a few notes about machines starting and stopping were left out.

| File | What it holds |
|---|---|
| `rounds.csv` | One line for each attempt at a round, 231 in all |
| `round_reports.jsonl` | The original report text of each attempt |
| `progress_reports.jsonl` | The longer reports after each step, with code updates and rule changes |
| `rule_changes.csv` | The changes to the pass rules |
| `human_cases/` | The 5 cases sent to a human, with all the evidence and Claude's answer |

Columns of `rounds.csv` that need a word:

- `in_application`: `yes` for the attempts behind the published counts, `no` for runs 1 and 2 and for repeated attempts.
- `attempt`, `attempts`: the Colab run did rounds 30 to 36 five times, because its saved state was lost.
- `rules_version`: the version of the pass rules at that time.
- `change`: `method` (a method card), `harness` (standing instructions), `weights` (training), `procedure` (how it makes suggestions), `shrink` (a smaller version).
- `judge`: what the judge said. Empty when the change was stopped before the judge.
- `tests_reason`: the reason for the decision in the report.
- `normal_pct_before` and the next three: right answers in percent for A and B, on normal and on harder problems. Empty for run 1, whose reports did not save them, and for rounds that were not tested.

In the reports "vault" means normal problems and "transfer" means harder ones. "You" and "the human" mean the person who answers for the loop. The desk is the small private web server that collected the reports.
