# How the pass rules changed

The judge model never changed. The rules for passing did. Nine changes on December 6, 2026 made them looser. The first was approved by me. The other eight were made by Claude under my general permission, without asking me about each one.

From the first to the last it took about 16 hours. All of them happened in run 3. Run 4 and the Colab run used the last rules, version 12, from the start.

| Version | Time (UTC) | After round | What got looser | Decided by |
|---|---|---|---|---|
| 3 | Dec 6, 01:16 | 0 | Where A itself writes fewer than 90% of its answers in the asked format, B is compared with A's own rate and not with 90% | approved by me |
| 4 | Dec 6, 05:27 | 5 | A new skill that holds on more problems can pass without the 10% saving in work | Claude |
| 5 | Dec 6, 05:53 | 8 | Harder problems that neither A nor B can solve no longer block a gain that holds on extra new problems | Claude |
| 6 | Dec 6, 06:52 | 14 | A method card may name answers from a small fixed set, such as weekday names | Claude |
| 7 | Dec 6, 07:20 | 17 | A small miss in answer format, below A's own rate, gets a second test and may end up to 4 points below A | Claude |
| 8 | Dec 6, 09:57 | 31 | The memorizing check compares B's gain on its training problems with its gain on new ones, not B's score alone | Claude |
| 9 | Dec 6, 12:51 | 48 | A format miss by one problem gets a second test with the same bar | Claude |
| 10 | Dec 6, 15:05 | 64 | A gain on normal problems can pass if harder ones keep their accuracy and need less than 10% more work | Claude |
| 11 | Dec 6, 16:52 | 70 | A drop of about one harder problem gets a second test and may end up to 4 points below A | Claude |

Version 1 was the start. Version 2 added the two success criteria and the steps that make the model smaller. Version 12 (Dec 6, 23:39) let the model write and run small programs. It did not loosen a pass rule.

Several changes came right after a round that had just failed the old rule: version 7 after round 16, version 8 after round 30, version 9 after round 46, version 10 after round 63 and version 11 after round 69.

## Why it matters

At least 6 of the 32 kept versions passed only because of the looser rules. Their own reports name rule version 5 or 10 as the reason: run 3 rounds 37, 72, 96 and 97, and Colab rounds 2 and 14. There may be more, because not every report names the rule that let the change pass.

The exact text of every rule change is in `loop/core.py` (`RULES_NOTES` and `RULES_LOOSER`) and in `records/progress_reports.jsonl`. The table is also in `records/rule_changes.csv`.
