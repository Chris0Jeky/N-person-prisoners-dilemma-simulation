# Does the right to leave help costly punishment take hold?

Cooperators, defectors, loners and punishers in the model of Hauert et al. (2007), extended over group sizes and fines, with imitation by the Fermi rule. Exact under rare mutation; the tests reproduce the published distributions of the original model.

![Figure](figure.png)

## What the runs show

- With a fine of 2 and the right to leave, everyone is a punisher 87% of the time in groups of 5 and 91% in groups of 20.
- Without exit, contributors hold the population at most 0.0% of the time at any size or fine, and defectors at least 100.0% at the highest fine.
- In groups of 5 with exit, everyone contributes 35% of the time at a fine of 0 and 91% at 2.
- Mutations are rare here, so at most two behaviours meet at a time.

## Parameters

```json
{
  "sizes": [
    5,
    6,
    8,
    10,
    12,
    15,
    20
  ],
  "r": 3.0,
  "fines": [
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0
  ],
  "population": 100,
  "beta": 1.0
}
```
