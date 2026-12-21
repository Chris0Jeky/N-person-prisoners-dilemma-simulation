# When do learners in a group settle on cooperation by themselves?

Groups of independent Q-learners play a public goods game, seeing their own last move and how many others cooperated. A published two-player argument (arXiv 2607.13607) is extended to groups: the habit whose two choices differ most in value, in its weakest situation, is the hardest to unlearn. The prediction is exact; cooperation is simulated, half of the runs starting from cooperative and half from defecting values.

![Figure](figure.png)

## What the runs show

- Q-learners cooperate at least half the time once the multiplier passes 1.46 for 2 (predicted 1.59), 2.13 for 3 (predicted 1.98), 2.74 for 4 (predicted 2.28), 3.38 for 5 (predicted 2.54). The prediction is where All-or-None becomes harder to unlearn than always defecting.
- Over 28 combinations of group size, learning rate, exploration and discount, the simulated switch minus the predicted one averages -0.04 for 2, +0.25 for 3, +0.55 for 4, +0.93 for 5 players.
- When they cooperate, all of them follow All-or-None for at most this share of rounds: 76% for 2, 86% for 3, 23% for 4, 4% for 5 players. Larger groups cooperate through mixed habits instead.
- With the paper's payoffs learners alone cooperate 19.6% with 2, 5.0% with 4, 5.0% with 7 players per game. To cooperate half the time they need a reward for mutual cooperation of 3.33 with 2, 4.51 with 4, more than 4.95 with 7, where the temptation is 5.
- Runs that start from cooperative values and runs that start from defecting ones end within 0.011 of each other in 90% of settings. The largest gap is 0.251, so close to a switch some runs still remember their start.

## Parameters

```json
{
  "sizes": [
    2,
    3,
    4,
    5
  ],
  "points": 13,
  "rate": 0.1,
  "explore": 0.1,
  "discount": 0.9,
  "other_rates": [
    0.15,
    0.2
  ],
  "other_explore": [
    0.15,
    0.2
  ],
  "other_discounts": [
    0.6,
    0.97
  ],
  "paper_sizes": [
    2,
    4,
    7
  ],
  "rewards": [
    2.6,
    2.8,
    3.0,
    3.2,
    3.4,
    3.6,
    3.8,
    4.0,
    4.2,
    4.4,
    4.6,
    4.8,
    4.95
  ],
  "rounds": 30000000,
  "other_rounds": 10000000,
  "replicates": 3,
  "seed": 1
}
```
