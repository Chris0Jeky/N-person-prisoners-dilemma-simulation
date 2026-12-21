# Which networks make cooperation cheapest to sustain?

The exact benefit-to-cost threshold of Allen et al. (2017) for the simulator's network families. Each value is exact for its graph; the intervals show how much random graphs of a family differ.

![Figure](figure.png)

## What the runs show

- At mean degree 8, cooperation needs a benefit-to-cost ratio of: random regular 9.33 ± 0.00, small world 9.36 ± 0.00, random 9.55 ± 0.01, scale-free 9.78 ± 0.06.
- Going from 4 to 10 links per agent raises the needed ratio from 4.3 to 12.5. Spreading the same number of links unevenly raises it by at most 14.7% in any graph.
- This is weak selection with payoffs averaged over neighbours. Networks where hubs collect the sum of many games can behave differently.

## Parameters

```json
{
  "agents": 100,
  "degrees": [
    4,
    6,
    8,
    10
  ],
  "graphs": 20,
  "seed": 1
}
```
