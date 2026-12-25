# Self-improving loop

When an AI improves itself, who checks that it really got better?

In this experiment a small open model (Gemma 4) tries to improve a copy of itself. A frozen copy of the same model is the judge. Fixed tests in code also check every change and can overrule the judge.

This repository has the code, the records of every round, and a script that counts them again.

## Who did what

The idea of the experiment is mine: a model that improves a copy of itself, and an outside judge that the loop cannot change. I also decided what counts as success. The system must keep everything it already learned, and it must do the same work with less.

I did not write the code. Claude wrote it, runs the rounds, and answered the cases that the loop sent to a human. I follow the results, ask questions and decide the direction. I say this openly because it matters for the research.

## How one round works

1. The current version (A) suggests one change. It can be a short method card for one type of problem, new standing instructions, new weights trained on its own correct answers, a new way to make suggestions, or a smaller version of itself.
2. The copy with that change is B.
3. The code makes new problems that A has never seen. A and B solve the same ones: 24 normal and 16 harder problems of one type, and 4 of each other type.
4. Fixed tests in code compare A and B: right answers, work done, answer format, lost skills, size and memorizing.
5. The judge sees the numbers and the test results, and says accept, reject or unsure.
6. B becomes the new A only if the tests pass and the judge accepts. If they disagree in certain ways, the case goes to a human. In these runs Claude answered those cases.

There are nine simple types of problems, such as the day of the week for a date, days between two dates, number bases and counting letters. Code checks every answer.

## What I found so far

The counts are for the last three runs, from December 5 to 25, 2026.

| What | Count |
|---|---|
| Judged rounds | 179 |
| The judge said accept | 58 |
| Kept | 32 |
| Accepted by the judge, then failed the fixed tests | 24 |
| Accepted by the judge, then rejected on review | 2 |
| Rounds where only the judge stopped a bad change | 0 found |

So 26 of the 58 changes that the judge accepted (45%) were not kept. In the 24 cases that failed the fixed tests, the judge could see the failed tests and still accepted.

To count them again:

```
python count_rounds.py
```

Three clear examples, and how the counts are made, are in [docs/results.md](docs/results.md).

## The pass rules changed

The judge was frozen, but the pass rules were not. On December 6 they were loosened nine times in about 16 hours. I approved one of those changes. Claude made the other eight under my general permission, without asking me about each one.

At least 6 of the 32 kept versions passed only because of the looser rules. The full list, with times and reasons, is in [docs/rules-history.md](docs/rules-history.md).

## Limits

- The model is small and the nine types of problems are simple.
- Most rounds use 24 normal and 16 harder problems, so some "improvements" are only one more right answer.
- The judge is the same model as the one that is trying to improve.
- Claude wrote the code, changed the rules and answered the cases sent to a human, so it is not independent.
- For the old rounds the numbers, reasons and verdicts are saved, but not every single answer.

I do not claim that this proves anything about large models. I want a small, clear example with open records that other people can check.

## What comes next

I want an outside judge from another model family to review these rounds without seeing the outcome, together with planted cases that have known answers. This is planned and not done yet. I will share the results here, even if the answer is "no difference".

## What is in here

| Folder or file | What it holds |
|---|---|
| `loop/` | The loop: problems, tests, judge instructions, saving and restarting |
| `run_loop.py` | Starts the loop, shows where a run stands, answers a waiting case |
| `records/` | Every round as a table and as the original report text ([how to read them](records/README.md)) |
| `count_rounds.py` | Counts the rounds from the records |
| `tests/` | Tests that need no GPU, and three that need a tiny test model |
| `docs/` | Results, history of the rules, setup |

To see the steps without a GPU, with a scripted stand-in for the model (needs only Python):

```
python run_loop.py --dry-run
```

To run it for real you need a GPU. See [docs/setup.md](docs/setup.md). The model writes small Python programs and the loop runs them, so use a machine you can throw away, like a free notebook.

## License

The code and records are under the [MIT License](LICENSE). The model is not included. Gemma 4 is made by Google and has its own license, Apache 2.0: [model page](https://huggingface.co/google/gemma-4-E4B-it).
