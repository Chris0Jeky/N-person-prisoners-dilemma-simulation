# Does a shared threat make groups cooperate, and does size matter?

The one-shot collective-risk dilemma of Santos & Pacheco (2011): below a target number of contributors, everyone loses everything with some probability. The full birth-death chain with mutation is solved exactly.

![Figure](figure.png)

## What the runs show

- When missing the target is certain ruin, 98% of groups of 2 reach it and 0% of groups of 40. The target is 50% of the group in every case.
- Without risk cooperation stays at or below 4.0%, kept up by mutation alone.

## Parameters

```json
{
  "sizes": [
    2,
    4,
    6,
    10,
    20,
    40
  ],
  "threshold_share": 0.5,
  "risks": [
    0.0,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0
  ],
  "cost": 0.1,
  "population": 100,
  "beta": 5.0,
  "mutation": 0.01
}
```
