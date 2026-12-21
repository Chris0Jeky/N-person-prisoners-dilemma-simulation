# How much of the Collaborative Hill survives when votes are shared?

The paper's two voting models are the ends of a dial: one co-player per vote (pairwise) or all of them (neighbourhood). Payoffs are the same at every setting. TFT results are exact and checked by simulation; Q-learning results are simulated.

![Figure](figure.png)

## What the runs show

- With 10% exploration, TFT agents cooperate 46.3% of the time under pairwise voting and 28.6% under neighbourhood voting. Letting just two co-players share a vote gives 37.5%, which is 50% of the whole drop.
- Simulation and exact theory differ by at most 0.0013 over 18 settings. Random instead of regular blocks move the exact value by at most 0.0237.
- Without noise, only pairwise voting keeps the hill. For every other vote size cooperation decays to zero; it first drops below one half at 2: round 27, 3: round 16, 4: round 13, 6: round 11, 12: round 9 (co-players per vote: round).
- 7 Q-learners: late cooperation 0.190 ± 0.008 at 1, 0.055 ± 0.001 at 2, 0.050 ± 0.000 at 3, 0.050 ± 0.000 at 6 co-players per vote.
- 3 Q-learners with 4 TFT agents: late cooperation 0.672 ± 0.009 at 1, 0.341 ± 0.002 at 2, 0.190 ± 0.004 at 3, 0.108 ± 0.006 at 6 co-players per vote.

## Parameters

```json
{
  "agents": 13,
  "explore": [
    0.02,
    0.1,
    0.3
  ],
  "replicates": 200,
  "rounds": 2000,
  "collapse_rounds": 120,
  "learning_agents": 7,
  "learning_replicates": 100,
  "learning_rounds": 20000,
  "seed": 1
}
```
