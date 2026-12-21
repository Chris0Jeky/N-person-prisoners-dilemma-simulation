# Does a public good that defection can damage sustain more cooperation?

The four-player stochastic game of Hilbe et al. (2018): after a round with any defection the next round is played with a lower multiplier. All 256 deterministic memory-one strategies compete. Exact.

![Figure](figure.png)

## What the runs show

- Cooperation passes one half at a multiplier of 1.49 when defection damages the good (predicted 1.42) and 1.67 when it does not (predicted 1.60).
- The gap is widest at 1.6: 98% against 9% cooperation, although the first group's game is never better than the second's.

## Parameters

```json
{
  "n": 4,
  "good": [
    1.25,
    1.275,
    1.3,
    1.325,
    1.35,
    1.375,
    1.4,
    1.425,
    1.45,
    1.475,
    1.5,
    1.525,
    1.55,
    1.575,
    1.6,
    1.625,
    1.65,
    1.675,
    1.7,
    1.725,
    1.75,
    1.775,
    1.8,
    1.825
  ],
  "bad": 1.2,
  "beta": 100.0,
  "error": 0.001,
  "population": 100
}
```
