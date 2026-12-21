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
| `populations` | What evolves in a large population that keeps trying new strategies? | Exact group play; the published result for pairs in [2026 work on direct reciprocity][d26] |
| `institutions` | Do exit and punishment rescue cooperation? | The published distributions of [Hauert et al. 2007][h07]: 72% punishers, 14% cooperators, 9% loners, 5% defectors |
| `learning` | When do independent learners settle on cooperation? | The two-player boundary of [the 2026 stability analysis][q26]; the Bellman equation, played out move by move |
| `linked` | Can favours between two people hold up a vote for the whole group? | Decision-by-decision play; payoffs added up person by person |
| `reputation` | Which shared norms keep a group cooperating? | The published numbers of stable norms in [2026 work on groups of three][r26]: 656, 250, 128 and 24; simulated populations |
| `votes` | How much does cooperation depend on how finely an agent can aim its vote? | The paper's plotted averages; the Markov solution in `repeated`; its own simulation |
| `networks` | Which networks favour cooperation, and what happens in group games on them? | Exact values in [Allen et al. 2017][a17]; the closed form for regular graphs; simulated fixation |
| `policies` | How does any other decision maker, such as a language model, play this game? | Move for move against `votes` |

## The vote dial

In the paper, pairwise voting lets an agent treat every other agent separately,
and neighbourhood voting gives it one move for all. The payoffs are the same:
the neighbourhood payoff is the average of `N - 1` two-player games. Only the
aim differs. `npdl.social.votes` makes the aim a parameter. Each agent splits its
co-players into blocks of `vote_size` and casts one vote per block.

```python
from npdl.social.votes import Voter, expected_cooperation

group = [Voter("tft", explore=0.1)] * 12 + [Voter("defect")]
for vote_size in (1, 2, 3, 4, 6, 12):
    print(vote_size, expected_cooperation(group, vote_size)[:12].mean().round(3))
```

The expected votes of proportional Tit-for-Tat depend linearly on the votes one
round earlier, so this is exact for any `N`, any mix of fixed agents and any
layout of the blocks. `simulate_votes` samples the rest, including Q-learners.

The same theory reproduces the four averages plotted in
`paper/avgStatic100.txt` to within 0.01, if exploring means that an action flips
with a 10% chance (the text describes a coin flip 10% of the time) and an agent
counts its own last vote in the group share, as the paper's code does.

It also matters whether the people who share my vote group me with the same others.
`make_mutual_layout(agents)` builds such closed circles from finite projective planes, for
7, 13 and 21 agents. Every circle is then a separate repeated game of `vote_size + 1`
players, which `repeated`, `evolution` and `populations` can solve.

## Bring your own agent

An agent is an object with `act(observation)`. The observation is plain data,
so the agent can be a function, a script or a service. Nothing here calls one.

```python
from npdl.social.policies import Always, FromFunction, TitForTat, play

def grudge(observation):
    burnt = {j for past in observation.received for j, m in past.items() if m == "defect"}
    return ["defect" if burnt & set(g) else "cooperate" for g in observation.groups]

match = play([FromFunction(grudge), TitForTat(), Always("defect")], vote_size=1, rounds=20)
match.cooperation[-1]
```

## Networks

```python
import networkx as nx
from npdl.social.networks import critical_ratio

critical_ratio(nx.random_regular_graph(4, 50, seed=1))  # 4.571...: cooperation needs b/c above this
critical_ratio(nx.star_graph(8))                        # inf: a star never favours cooperation
```

`simulate_groups` runs group games of any size on any `GroupStructure`. Install
`npdl[fast]` to compile it with Numba; results are the same without it.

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
- [Allen et al. 2017][a17], Evolutionary dynamics on any population structure
- [Hilbe, Šimsa, Chatterjee & Nowak 2018][h18], Cooperation in stochastic games

- [Equilibrium stability as a driver of cooperation among Q-learners][q26], 2026
- [Indirect reciprocity beyond pairwise interactions][r26], 2026
- [Hauser, Hendriks, Rand & Nowak 2016][h16], Think global, act local
- [Simple evolution drives direct reciprocity to maximum payoff][d26], 2026

[d26]: https://arxiv.org/abs/2608.06147
[h16]: https://pmc.ncbi.nlm.nih.gov/articles/PMC5093714/
[r26]: https://arxiv.org/abs/2604.25175
[q26]: https://arxiv.org/abs/2607.13607
[h07]: https://personal.math.ubc.ca/~hauert/publications/reprints/hauert_science07.pdf
[sp11]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3127907
[p14]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4230726
[h15]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4425415
[a17]: https://arxiv.org/abs/1605.06530
[h18]: https://christian-hilbe.github.io/files/2018_hilbe_nature.pdf
