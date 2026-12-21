# Can reputation replace aim when everyone gets the same move?

A public goods game in which players are seen as good or bad, make one move for the whole group and are judged by a shared norm. Every norm and every way of acting is checked against every rare alternative, after arXiv 2604.25175. For groups of 4 and more, norms and residents may only ask whether all co-players are good, while mutants may count them. All results are exact for an endless population that agrees on who is good.

![Figure](figure.png)

## What the runs show

- At a multiplier of 1.1, with 1% of moves and judgements going wrong, the best stable norm gives cooperation of 97% with 2, 95% with 3, 93% with 4, 92% with 5, 90% with 6, 89% with 7 players.
- At a multiplier of 1.1, with 5% of moves and judgements going wrong, the best stable norm gives cooperation of 87% with 2, 76% with 3, 67% with 4, 57% with 5, 46% with 6, 0% with 7 players.
- At a multiplier of 1.1, with 10% of moves and judgements going wrong, the best stable norm gives cooperation of 72% with 2, 0% with 3, 0% with 4, 0% with 5, 0% with 6, 0% with 7 players.
- At a multiplier of 1.5, with 1% of moves and judgements going wrong, the best stable norm gives cooperation of 97% with 2, 95% with 3, 93% with 4, 92% with 5, 90% with 6, 89% with 7 players.
- At a multiplier of 1.5, with 5% of moves and judgements going wrong, the best stable norm gives cooperation of 87% with 2, 80% with 3, 75% with 4, 70% with 5, 65% with 6, 61% with 7 players.
- At a multiplier of 1.5, with 10% of moves and judgements going wrong, the best stable norm gives cooperation of 77% with 2, 68% with 3, 60% with 4, 54% with 5, 0% with 6, 0% with 7 players.
- With 1% errors, cooperation in more than half of all moves becomes stable at a multiplier of 1.005 with 2, 1.007 with 3, 1.008 with 4, 1.009 with 5, 1.010 with 6, 1.010 with 7 players.
- With 5% errors, cooperation in more than half of all moves becomes stable at a multiplier of 1.031 with 2, 1.047 with 3, 1.061 with 4, 1.077 with 5, 1.185 with 6, 1.202 with 7 players.
- With 10% errors, cooperation in more than half of all moves becomes stable at a multiplier of 1.079 with 2, 1.140 with 3, 1.374 with 4, 1.452 with 5, 5.019 with 6, 5.893 with 7 players.
- Remembering only the last round (All-or-None) needs 1.33 with 2, 1.50 with 3, 1.60 with 4, 1.67 with 5, 1.71 with 6, 1.75 with 7 players even when errors are rare.
- Asking only whether everyone else is good gives as much cooperation as counting how many are in 25 of 28 cases with groups of up to 3. The most it loses is 18%.
- In groups of 3 with 2% errors the number of stable pairs is 24 at 1.02, 128 at 1.1, 210 at 1.3, 250 at 1.5, 602 at 1.75, 656 at 2, out of 131,072.

## Parameters

```json
{
  "sizes": [
    2,
    3,
    4,
    5,
    6,
    7
  ],
  "full_sizes": [
    2,
    3
  ],
  "noises": [
    0.001,
    0.003,
    0.01,
    0.02,
    0.05,
    0.1,
    0.15
  ],
  "shown_noises": [
    0.01,
    0.05,
    0.1
  ],
  "shown_multipliers": [
    1.1,
    1.5
  ],
  "count_noise": 0.02,
  "multipliers": [
    1.02,
    1.1,
    1.3,
    1.5,
    1.75,
    2.0
  ]
}
```
