# Can private favours hold up a vote that nobody can aim?

Every round each player contributes or not to a public good of the whole group, then decides for each partner separately whether to do it a favour, knowing who contributed. A share of the stakes moves from the public good to the favours. All 512 ways of contributing and answering a partner compete under rare mutation (exact), with and without a fixed number of guardians, and Q-learners play the same game (simulated). Inspired by the experiments of Hauser et al. 2016 (PMC5093714).

![Figure](figure.png)

## What the runs show

- A free rider who loses all its favours would be worse off once 33% of the stakes are private (groups of 80). Yet even beyond that, evolved contributions never exceed 20%, at any share up to 80% and any group size tried.
- The favours themselves do well: they are done 93% to 97% of the time once a fifth of the stakes is private. Friends keep helping each other and overlook what the other does to the group, because refusing a friend costs the one who refuses.
- If contributions stay hidden, so that favours can only answer favours, players contribute at most 1.0% of the time, which is their error rate.
- Some people may insist: guardians always contribute and only help people who do. For everybody else to contribute half the time, guardians must make up more than 80% with 5 players and 30% private; more than 80% with 20 players and 30% private; more than 80% with 80 players and 30% private; 46% with 5 players and 50% private; 54% with 20 players and 50% private; 56% with 80 players and 50% private; 40% with 5 players and 70% private; 44% with 20 players and 70% private; 45% with 80 players and 70% private.
- Q-learners in groups of 5 contribute 5.0% at 0%, 5.1% at 10%, 6.1% at 20%, 8.0% at 30%, 10.6% at 40%, 14.0% at 50%, 18.1% at 60%, 22.3% at 70%, 29.7% at 80% private (their exploration alone gives 5%).
- Q-learners in groups of 20 contribute 5.0% at 0%, 5.0% at 10%, 5.5% at 20%, 6.8% at 30%, 8.6% at 40%, 11.3% at 50%, 15.1% at 60%, 19.7% at 70%, 25.9% at 80% private (their exploration alone gives 5%).

## Parameters

```json
{
  "sizes": [
    5,
    20,
    80
  ],
  "multiplier": 1.5,
  "gain": 3.0,
  "shares": [
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8
  ],
  "guarded_shares": [
    0.3,
    0.5,
    0.7
  ],
  "guardians": [
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8
  ],
  "error": 0.01,
  "population": 100,
  "beta": 5.0,
  "learner_sizes": [
    5,
    20
  ],
  "explore": 0.1,
  "rounds": 2000000,
  "replicates": 4,
  "seed": 1
}
```
