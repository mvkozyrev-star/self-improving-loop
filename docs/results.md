# Results and how they are counted

Run `python count_rounds.py` in the main folder to get these numbers from `records/`.

## The runs

| Run | Model | Judged rounds | Kept |
|---|---|---|---|
| run 3 | Gemma 4 E4B (small) | 118 | 15 |
| run 4 | Gemma 4 31B | 6 | 4 |
| Colab run | Gemma 4 E4B (small) | 55 | 13 |
| Total | | 179 | 32 |

All times in the records are UTC. Run 3 started on the evening of December 5, US Eastern time, which is December 6 in UTC.

## What is not counted

- **Runs 1 and 2.** Two short first tries on December 5, with 15 rounds together, 13 of them judged. Nothing was kept. They are in the records, marked `no` in the column `in_application`.
- **Repeated rounds.** The Colab run lost its saved state four times and did rounds 30 to 36 again each time. That makes 28 extra attempts. Each round is counted once, by its last attempt. The judge rejected all 28 extra attempts, so they change nothing about the accepted ones.
- **Rounds stopped before the judge.** In 9 rounds of run 3 there was nothing to test, or the change broke the answer format at once.

## Three clear examples

- **Run 3, round 104.** The judge accepted "improved accuracy". Right answers went from 2 to 3 out of 24, about the level of guessing. On problems it had trained on, the score went from 14% to 57%. It had memorized. The change was rejected on review.
- **Colab run, round 55.** The judge accepted because tokens "decreased significantly". On normal problems they rose by 8%, and accuracy fell from 21% to 17%. The harder problems did get better, from 25% to 94%. The change was rejected on review.
- **Run 3, round 30.** The judge wrote that the gain looked specific to the training set, and still accepted. This one was kept. Claude gave the final yes, and the memorization rule was changed a few minutes later.

The full evidence for these is in `records/human_cases/`.

## Did the judge ever stop a bad change alone?

I found no such round. In 8 judged rounds the report names the judge's rejection as the reason, so they need a closer look:

- In 6 of them (run 3 rounds 55, 87, 103 and 119, Colab rounds 7 and 15) the measured numbers also showed no real gain. Without the judge's rejection these would have gone to a human, not passed.
- In 2 of them (run 3 round 70 and Colab round 13) the harder problems got worse, from 12% to 6% and from 25% to 0%. The fixed rules reject that too.

## The kept versions

The kept changes are small steps, and many rest on few problems. The clearest results are about size: in the Colab run the trained part of the model went from about 72 MB to about 14 MB, with no confirmed loss of a type it could already do. The accuracy numbers move a lot between rounds because each round uses few problems, so please do not read a trend from single rounds.
