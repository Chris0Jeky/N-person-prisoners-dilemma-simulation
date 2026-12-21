# Can evolution hold the Hill when several people share a vote?

With the paper's payoffs. First, whether my circle also groups me: blocks from finite projective planes, in which any two agents share exactly one block, against blocks that overlap at random (exact). Closed blocks of k co-players are separate repeated games of k + 1, so evolution along the dial can be studied there: exactly when mutations are rare, and by simulating a large population that keeps trying new memory-one strategies, the process of arXiv 2608.06147 extended from pairs to groups.

![Figure](figure.png)

## What the runs show

- It matters whether the people who share my vote also share theirs. With 10% exploration Tit-for-Tat agents beside one defector cooperate 37.7% against 30.0% for 7 agents with 2 per vote; 41.6% against 35.6% for 13 agents with 3 per vote; 43.8% against 39.5% for 21 agents with 4 per vote (closed circles against open ones). A closed circle keeps a defection inside it.
- With at most 1% of moves going wrong, 24 of 24 runs with pairwise votes and 17 of 48 runs with shared votes end above 80% cooperation. The other runs with shared votes settle lower, often near one half, and can stay there for the whole run.
- Pairwise votes: mean cooperation (lowest to highest run) is 98% at 0.0001 (96% to 98%), 97% at 0.001 (95% to 98%), 92% at 0.003 (88% to 95%), 85% at 0.01 (82% to 90%), 60% at 0.03 (54% to 71%), 16% at 0.1 (15% to 17%), by the chance that a move goes wrong.
- 2 co-players per vote: mean cooperation (lowest to highest run) is 85% at 0.0001 (23% to 98%), 55% at 0.001 (37% to 97%), 47% at 0.003 (19% to 96%), 70% at 0.01 (29% to 94%), 6% at 0.03 (6% to 6%), 11% at 0.1 (11% to 11%), by the chance that a move goes wrong.
- 3 co-players per vote: mean cooperation (lowest to highest run) is 63% at 0.0001 (33% to 96%), 60% at 0.001 (27% to 97%), 63% at 0.003 (41% to 95%), 44% at 0.01 (12% to 82%), 34% at 0.03 (32% to 36%), 11% at 0.1 (11% to 12%), by the chance that a move goes wrong.
- If mutations are rare, so that only two strategies ever meet, cooperation stays between 7% and 22% in every case, pairwise votes included. That model has 100 players and only all-or-nothing rules, so variety is not the only difference.
- By mutation, with 1 per vote: 77% at 0.001 (45% to 95%), 75% at 0.003 (56% to 95%), 86% at 0.03 (85% to 87%).
- By mutation, with 2 per vote: 36% at 0.001 (20% to 97%), 50% at 0.003 (18% to 96%), 51% at 0.03 (29% to 75%).
- By mutation, with 3 per vote: 15% at 0.001 (2% to 47%), 42% at 0.003 (2% to 79%), 52% at 0.03 (33% to 78%).
- By size, with 1 per vote: 75% at 240 players (69% to 84%).
- By size, with 2 per vote: 44% at 240 players (20% to 84%).
- By size, with 3 per vote: 26% at 240 players (8% to 44%).
- Where shared votes hold the Hill, players almost always cooperate after a unanimous round (98%) and rarely after a single defection (7%).
- Half of the runs start from pure defection and half from random strategies. Between the third and the last quarter single runs still move by 0.007 (median) and at most 0.60. Populations stay in one habit for a long time and then switch, so a mean over runs is a rough guide for shared votes.

## Parameters

```json
{
  "agents": [
    7,
    13,
    21
  ],
  "explore": [
    0.02,
    0.05,
    0.1,
    0.2,
    0.3
  ],
  "vote_sizes": [
    1,
    2,
    3
  ],
  "errors": [
    0.0001,
    0.001,
    0.003,
    0.01,
    0.03,
    0.1
  ],
  "base_error": 0.01,
  "mutation": 0.01,
  "mutations": [
    0.001,
    0.003,
    0.03
  ],
  "population": 1200,
  "populations": [
    240
  ],
  "rare_population": 100,
  "beta": 5.0,
  "generations": 60000,
  "replicates": 6,
  "seed": 1
}
```
