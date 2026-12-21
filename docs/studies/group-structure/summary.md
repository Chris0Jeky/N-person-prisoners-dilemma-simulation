# Do the same meetings help more as pairs or as larger groups?

Random regular hypergraphs in which every player has the same number of co-player meetings and the same total stake, arranged as many small groups or few large ones. Strategies spread by imitation. Simulated.

![Figure](figure.png)

## What the runs show

- Return per contribution (r / n) at which half the population cooperates, by group size: 2: 0.98; 3: 0.96; 4: 0.91; 5: 0.85; 7: 0.70. In a well-mixed population it is 1 for every size.
- The multiplier r at the same points moves the other way, because larger groups divide it among more people: 2: 2.0; 3: 2.9; 4: 3.6; 5: 4.2; 7: 4.9.
- Each point averages 10 random structures of 2100 players.

## Parameters

```json
{
  "groups": [
    2,
    3,
    4,
    5,
    7
  ],
  "meetings": 12,
  "returns": [
    0.5,
    0.6,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
    1.05
  ],
  "players": 2100,
  "sweeps": 3000,
  "noise": 0.1,
  "runs": 10,
  "seed": 1
}
```
