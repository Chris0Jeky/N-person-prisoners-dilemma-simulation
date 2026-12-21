# Social dilemmas at scale: `npdl.social`

`npdl.core` simulates one population move by move. `npdl.social` answers
questions that would need thousands of such runs, with exact calculations where
they exist and batched simulation where they do not.

## Why these pieces

The simulator could compare pairwise and group play for fixed line-ups of
agents. It could not say which strategies would *survive*, whether a result
depended on the group size, the noise or the payoffs, or whether a number was
right. Each addition is here because it lets one of those questions be asked,
and because a published or closed-form result exists to check it against.

| Module | Question it answers | Checked against |
|---|---|---|
| `games` | What kind of dilemma is this payoff table, and where does it settle? | `npdl.core` payoff matrix; Diekmann's volunteer's dilemma equilibrium; the two interior states of [Santos & Pacheco 2011][sp11] |
| `repeated` | What do memory-one players earn when they meet again and again? | `npdl.core` runs; full state-space solution; the payoff relation of zero-determinant strategies in [Hilbe et al. 2015][h15] |
| `evolution` | Which strategies does selection favour? | Moran closed form; dominance of All-or-None in [Pinheiro et al. 2014][p14]; cooperation in the four-player stochastic game of [Hilbe et al. 2018][h18] |
| `institutions` | Do exit and punishment rescue cooperation? | The published distributions of [Hauert et al. 2007][h07]: 72% punishers, 14% cooperators, 9% loners, 5% defectors |

## Examples

What kind of dilemma is it?

```python
from npdl.social.games import collective_risk

game = collective_risk(n=6, threshold=3, risk=0.9, cost=0.1)
game.classify()    # 'mixed': cooperate only when you can be pivotal
game.equilibria()  # stable at 0, unstable at 0.13, stable at 0.72
```

Exact repeated play, for any mix of strategies:

```python
from npdl.social.games import linear_dilemma
from npdl.social.repeated import all_d, play_group, proportional_tft

group = [proportional_tft(3), proportional_tft(3), all_d(3)]
play_group(linear_dilemma(3), group, error=0.05).cooperation
```

Let all 256 deterministic memory-one strategies compete in a four-player game.
This is exact and takes about a second:

```python
from npdl.social.evolution import evolve_repeated
from npdl.social.games import public_goods
from npdl.social.repeated import pure_strategies, tables

outcome = evolve_repeated(
    public_goods(4, r=2.0), tables(pure_strategies(4)), beta=1.0, error=0.01
)
outcome.cooperation, outcome.share.max()
```

## Conventions

- Action 1 is cooperate, 0 is defect. `k` counts cooperating *co-players*.
- `linear_dilemma` is the paper's game and equals the engine's payoff matrix.
- An error flips an intended action. Long-run averages need some error to be
  unique; a discount below 1 replaces them with expected play in a finite game.
- Evolution assumes rare mutation, so the population is uniform most of the time.
  `population_chain` drops that assumption for one-shot games.

## Sources

Read for this work in December 2026.

- [Hauert, Traulsen, Brandt, Nowak & Sigmund 2007][h07], Via freedom to coercion
- [Santos & Pacheco 2011][sp11], Risk of collective failure
- [Pinheiro, Vasconcelos, Santos & Pacheco 2014][p14], All-or-none strategies
- [Hilbe, Wu, Traulsen & Nowak 2015][h15], Zero-determinant strategies in
  multiplayer games
- [Hilbe, Šimsa, Chatterjee & Nowak 2018][h18], Cooperation in stochastic games

[h07]: https://personal.math.ubc.ca/~hauert/publications/reprints/hauert_science07.pdf
[sp11]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3127907
[p14]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4230726
[h15]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4425415
[h18]: https://christian-hilbe.github.io/files/2018_hilbe_nature.pdf
