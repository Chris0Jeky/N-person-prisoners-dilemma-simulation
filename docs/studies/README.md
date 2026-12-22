# Studies

Eleven questions, each with a table, a figure and a manifest. Reproduce any of
them with `python run.py study run NAME`; the numbers below come from these
folders. On four cores `learning-groups` takes about six minutes, `dial-evolution`
about four and the others under three together, with `--jobs 4`.

"Exact" means calculated without sampling. Other values are means with 95%
confidence intervals over independent runs.

| Study | What it shows | Kind |
|---|---|---|
| [vote-dial](vote-dial/summary.md) | One step away from pairwise voting costs half of the Collaborative Hill. | exact, simulated |
| [group-size](group-size/summary.md) | With one move for the whole group, All-or-None still sustains cooperation above a multiplier near 2n / (n + 1). | exact |
| [aimed-help](aimed-help/summary.md) | Private favours thrive beside a group vote but do not hold it up, unless about half the people insist. | exact, simulated |
| [changing-games](changing-games/summary.md) | A public good that defection damages sustains cooperation where a permanently better one does not. | exact |
| [dial-evolution](dial-evolution/summary.md) | Evolution holds the Hill reliably with pairwise votes and only sometimes with shared ones. | exact, simulated |
| [exit-and-punishment](exit-and-punishment/summary.md) | Costly punishment takes over when people may leave, and never when they may not. | exact |
| [collective-risk](collective-risk/summary.md) | Certain ruin moves groups of 2 to 10 to act, and groups of 20 or 40 not at all. | exact |
| [group-reputation](group-reputation/summary.md) | Knowing who is good lets one shared vote hold cooperation at far lower payoffs, until about one judgement in ten goes wrong. | exact |
| [learning-groups](learning-groups/summary.md) | Learners alone climb the Hill only if cooperation pays much better, and more so in larger groups. | simulated, theory exact |
| [networks](networks/summary.md) | How many links agents have matters much more than how unevenly they are spread. | exact per graph |
| [group-structure](group-structure/summary.md) | Larger groups need a lower return per contribution but a higher multiplier. | simulated |

## The main result: where the Hill ends

![Vote dial](vote-dial/figure.png)

The paper compares two voting models. In pairwise voting an agent treats every
other agent separately and cooperation survives. In neighbourhood voting it makes
one move for all and cooperation collapses. The payoffs are the same in both, so
the difference is how finely an agent can aim. Making that a dial shows where the
change happens.

- **It happens at the first step.** Among 12 Tit-for-Tat agents and one defector
  with 10% exploration, cooperation is 46.3% when every co-player gets a separate
  vote, 37.5% when two share one, and 28.6% when all twelve do. Half of the drop
  comes from the first step.
- **Without noise the Hill is a knife edge.** Pairwise voting settles at 11/12.
  Every coarser vote ends at zero, sooner or later: with two co-players per vote it
  takes 27 rounds to fall below one half, with twelve it takes 9.
- **Learners fall too.** Three Q-learners with four Tit-for-Tat agents cooperate
  67.2 ± 0.9% of the time with separate votes, 34.1 ± 0.2% with two per vote and
  10.8 ± 0.6% with six.
- **Learners alone barely climb.** Seven Q-learners reach 19.0 ± 0.8% under
  pairwise voting and drop to the 5% exploration floor as soon as three share a
  vote. Here the Hill needs reciprocators to stand on.

Limits: one learning algorithm with one set of parameters, blocks that never
change, and the paper's payoffs. The Tit-for-Tat results are exact for the rule
that answers a block with the share of it that cooperated.

## What can replace aim?

If the Hill rests on aiming votes, what else could hold it when a vote is shared? Four
studies try one answer each, for groups that make one move for several people.

| Instead of aiming | Does a shared vote hold? | Study |
|---|---|---|
| Better payoffs, learners alone | Yes, but the reward must rise from 3 to 4.5 of a temptation of 5 with four players, against 3.3 in pairs | [learning-groups](learning-groups/summary.md) |
| Many players trying many strategies | Sometimes: 17 of 48 populations, against 24 of 24 with pairwise votes, and none at the paper's noise | [dial-evolution](dial-evolution/summary.md) |
| Knowing who is in good standing | Yes, almost for free, until about one judgement in ten is wrong | [group-reputation](group-reputation/summary.md) |
| Private favours beside the vote | No, unless about half the people insist | [aimed-help](aimed-help/summary.md) |

What works is information that follows a person around. What does not is hoping that
people enforce the group's interest in their private dealings.

## Can evolution hold it?

![Evolution along the vote dial](dial-evolution/figure.png)

All with the paper's payoffs.

- **Pairwise votes are safe, shared votes are a gamble.** In populations of 1,200 with 1%
  mutation and at most 1% of moves going wrong, all 24 runs with pairwise votes end above
  80% cooperation. With two or three co-players per vote 17 of 48 do. The rest get stuck
  lower, often near one half.
- **The paper's noise ends it for all.** When 10% of moves go wrong, cooperation falls to
  16% with pairwise votes and 11% with shared ones.
- **Rare mutation hides all of this.** If only two strategies ever meet, cooperation stays
  below 23% at every vote size. That exact model also has fewer players and only
  all-or-nothing rules, so variety is not the only difference.
- **Closed circles protect.** If the people who share my vote also share theirs, one
  defector does less damage: Tit-for-Tat agents cooperate 37.7% of the time against
  30.0% with overlapping circles (7 agents, two per vote, 10% exploration, exact).

Limits: six runs per setting that can stay in one habit for tens of thousands of
generations, strategies that remember one round, and closed circles throughout the
evolution part. With overlapping circles, votes are not separate games and evolution
there is still open.

## Can learners climb the Hill alone?

![Learners in groups](learning-groups/figure.png)

With the paper's payoffs, Q-learners without any Tit-for-Tat partner cooperate 20% of
the time in pairs and stay at the exploration floor of 5% when four or seven share a
vote. That is a matter of payoffs, not of learning as such:

- **Pairs need a little more, groups need a lot more.** Cooperating half the time takes
  a reward for mutual cooperation of 3.33 in pairs and 4.51 with four per vote, where
  the temptation is 5. With seven, 4.95 is not enough.
- **A two-player theory carries over, up to a point.** The habit that is hardest to
  unlearn should win. That predicts the switch within 0.04 of the multiplier on average
  for pairs and 0.25 for three, but is too hopeful by 0.55 for four and 0.93 for five.
- **Larger groups cooperate without one shared habit.** Above the switch, pairs and
  threes mostly all follow All-or-None. Fives almost never do.

Limits: tabular learners that remember one round, constant learning and exploration
rates, 28 combinations of settings. Close to a switch some runs still remember how
they started; the largest gap is 0.25, with seven players at the edge of the range.

## Can reputation replace aim?

![Reputation in groups](group-reputation/figure.png)

Players make one move for the whole group, but know who is in good standing. Every
norm and every way of acting is checked against every rare alternative.

- **Yes, and cheaply, when judgement is reliable.** With 1% errors cooperation is
  stable from a multiplier of 1.007 in groups of 3 and 1.010 in groups of 7.
  Remembering only the last round takes 1.50 and 1.75.
- **It is not robust to the paper's noise.** At a multiplier of 1.5 with 10% errors the
  best stable norm gives 68% cooperation in groups of 3 and 54% in groups of 5. In
  groups of 6 and 7 none of the simple norms that were searched is stable.
- **A simple question is usually enough.** Asking only whether everyone else is good does
  as well as counting how many are in 25 of 28 cases with groups of 2 and 3, and loses
  at most 18 points.

Limits: everyone agrees on who is good, the population is endless, and norms are fixed
while behaviour evolves. For groups of 4 and more only the simple norms were searched, so
a richer norm could do better there.

## Can private favours hold up the group vote?

![Private favours beside a group vote](aimed-help/figure.png)

Each player makes one contribution for the whole group, then decides for each partner
separately whether to do it a favour, knowing who contributed. In published experiments
that link kept large groups contributing.

- **Here it does not.** Evolved contributions never exceed 20%, even with 80% of the
  stakes in private favours. The favours do fine: 93% to 97% are done.
- **The reason is that policing costs the police.** Refusing a friend over a missed
  contribution also ends one's own favours, so overlooking it spreads. A free rider who
  lost all its favours would be worse off from a third of the stakes on.
- **People who insist change that, in numbers.** With half the stakes private, everybody
  else contributes half the time once 46% to 56% of the population only helps
  contributors. With 30% private, even 80% is not enough.
- **Learners agree.** Q-learners contribute 14% of the time in groups of 5 with half the
  stakes private, against 5% from exploration alone.

Limits: rare mutation in a population of 100, contributions that do not react to the
group, one multiplier (1.5) and one worth of a favour (3). People in the
experiments did withhold favours from low contributors. Here nothing makes players do
that, so the difference points at what people bring with them, which is not modelled.

## Surprises and nulls

- **All-or-None escapes the valley.** The vote dial shows Tit-for-Tat collapsing
  under one vote per round. Evolution over all memory-one strategies does not
  collapse: in groups of 2, 3 and 4 cooperation passes one half at multipliers of
  1.37, 1.59 and 1.76. The rule fails, not every rule. This needs few errors and
  full knowledge of how many cooperated.
- **The simple threshold is a little too optimistic.** 2n / (n + 1) predicts 1.33,
  1.50 and 1.60. The evolved values are 3% to 10% higher.
- **Exit works at every fine above zero that we tried.** A fine of 0.25 does as
  well as 2. Without exit, contributors hold the population less than 0.1% of the
  time at any fine.
- **Uneven networks cost little here.** Scale-free networks need at most 14.7% more
  benefit than an even network with as many links. This is weak selection with
  averaged payoffs. With payoffs summed over many games, hubs can behave
  differently, and that is not tested here.

## Add a study

A study is one module in `npdl/studies/` that ends in a `Study(...)` entry:
parameters, a function that returns a table, one that draws it, and one that states
findings from the table. Import the module in `npdl/studies/__init__.py` to add it to
the command line and the test suite, and publish its folder here.

## Check the published numbers

```
python run.py study check vote-dial          # or several names, or all
```

This computes the study again with the parameters saved in its folder and compares
every number in the table. Run it after changing anything in `npdl/social/`.
