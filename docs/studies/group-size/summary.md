# Can reciprocity evolve when groups grow and votes cannot be aimed?

Repeated public goods games in which each player makes one move for the whole group. Every deterministic memory-one strategy competes in a population under rare mutation. The calculation is exact, so there are no error bars.

![Figure](figure.png)

## What the runs show

- All 16, 64, 256 deterministic memory-one strategies compete at each group size. Cooperation passes one half at these multipliers: 2: 1.37 (predicted 1.33); 3: 1.59 (predicted 1.50); 4: 1.76 (predicted 1.60).
- The prediction asks only whether a single defection pays against All-or-None players, who cooperate after a unanimous round.
- Where cooperation exceeds 90%, All-or-None is the most common strategy in this share of the settings: 2: 100%; 3: 100%; 4: 100%.
- The needed return per contribution, r / n, is 0.69 for groups of 2, 0.53 for groups of 3, 0.44 for groups of 4. In a one-shot game it would be 1 for every size.
- Everyone sees how many cooperated, and errors are rare (0.001 per move).

## Parameters

```json
{
  "sizes": [
    2,
    3,
    4
  ],
  "multipliers": [
    1.05,
    1.1,
    1.15,
    1.2,
    1.25,
    1.3,
    1.35,
    1.4,
    1.45,
    1.5,
    1.55,
    1.6,
    1.65,
    1.7,
    1.75,
    1.8,
    1.85,
    1.9,
    1.95,
    2.0,
    2.05,
    2.1,
    2.15,
    2.2,
    2.25,
    2.3,
    2.35,
    2.4,
    2.45,
    2.5,
    2.55,
    2.6,
    2.65,
    2.7,
    2.75,
    2.8,
    2.85,
    2.9,
    2.95,
    3.0
  ],
  "beta": 10.0,
  "error": 0.001,
  "population": 100
}
```
