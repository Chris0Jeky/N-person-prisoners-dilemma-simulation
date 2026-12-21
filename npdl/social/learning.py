"""When do learners in a group settle on cooperation?

Independent Q-learners that remember the last round (their own move and how many
co-players cooperated) keep wandering between a few joint habits. Which habit
they spend their time in depends on how hard it is to leave: a habit is fragile
if, in some situation, the learned values of the two moves are close together,
because a short run of bad luck then flips the choice.

For two players that idea predicts when Win-Stay Lose-Shift beats always
defecting (`"Equilibrium stability as a driver of cooperation among Q-learners"
<https://arxiv.org/abs/2607.13607>`_). This module computes the same margin for
groups of any size, where Win-Stay Lose-Shift becomes All-or-None, and simulates
the learners to test it.
"""

from typing import NamedTuple, Optional, Union

import numpy as np

from npdl.social._jit import njit
from npdl.social.games import Game
from npdl.social.repeated import MemoryOne, _binomial, _convolve, all_d, all_or_none


def optimal_values(
    game: Game, habit: MemoryOne, explore: float, discount: float
) -> np.ndarray:
    """Long-run value of each move when every co-player keeps to ``habit``.

    Args:
        game: Stage game.
        habit: Strategy of all co-players, who explore with ``explore``.
        explore: Chance that a move is replaced by a coin flip.
        discount: Weight of the next round, below 1.

    Returns:
        Array ``[own last move, cooperating co-players, move]``, scaled by
        ``1 - discount`` so values are in units of one round's payoff.
    """
    if not 0 <= discount < 1:
        raise ValueError(f"discount must lie in [0, 1), got {discount}")
    if habit.n != game.n:
        raise ValueError(f"{game.name} needs a habit for {game.n} players")
    n = game.n
    play = habit.table * (1 - explore) + explore / 2
    # Moves the co-players make next, given (own, k)
    after = np.zeros((2, n, n))
    for own in (0, 1):
        for k in range(n):
            stay = (
                _binomial(k, play[1, k - 1 + own : k + own]) if k else np.ones((1, 1))
            )
            join = (
                _binomial(n - 1 - k, play[0, k + own : k + own + 1])
                if k < n - 1
                else np.ones((1, 1))
            )
            after[own, k] = _convolve(stay, join)[0]
    # A move earns now and leads to the state (move, co-players' moves)
    reward = (1 - discount) * np.einsum("okj,mj->okm", after, game.table)
    states = 2 * n
    # leads[s, m, s']: chance that move m in situation s leads to situation s'
    leads = np.zeros((states, 2, states))
    for m in (0, 1):
        leads[:, m, m * n : (m + 1) * n] = after.reshape(states, n)
    reward = reward.reshape(states, 2)
    # Policy iteration: exact, and quick even when the discount is close to 1
    best = np.zeros(states, dtype=int)
    while True:
        rows = np.arange(states)
        worth = np.linalg.solve(
            np.eye(states) - discount * leads[rows, best], reward[rows, best]
        )
        value = reward + discount * leads @ worth
        better = np.where(
            np.abs(value[:, 0] - value[:, 1]) < 1e-12, best, value.argmax(1)
        )
        if (better == best).all():
            return value.reshape(2, n, 2)
        best = better


def stability_margin(
    game: Game, habit: MemoryOne, explore: float, discount: float
) -> float:
    """Smallest advantage of following ``habit`` over the other move.

    Negative if some situation makes leaving the habit worthwhile, in which case
    it is not an equilibrium for learners.
    """
    value = optimal_values(game, habit, explore, discount)
    chosen = np.round(habit.table).astype(int)
    advantage = value[..., 1] - value[..., 0]
    return float(np.where(chosen == 1, advantage, -advantage).min())


def critical_discount(game: Game, explore: float) -> float:
    """Discount above which All-or-None is harder to leave than defection.

    Returns ``nan`` if defection is the more stable habit at every discount.
    """
    from scipy.optimize import brentq

    def lead(discount):
        return stability_margin(
            game, all_or_none(game.n), explore, discount
        ) - stability_margin(game, all_d(game.n), explore, discount)

    top = 1 - 1e-6
    if lead(top) < 0:
        return float("nan")
    return 0.0 if lead(0.0) > 0 else float(brentq(lead, 0.0, top, xtol=1e-6))


class LearningResult(NamedTuple):
    """Where a group of learners spent its time.

    Attributes:
        cooperation: Share of all moves that were cooperative.
        all_or_none: Share of rounds in which every learner's habit was
            All-or-None.
        all_defect: Share of rounds in which every learner always defected.
        habit: ``habit[own last move, k]`` is the share of rounds in which a
            learner in that situation would have chosen to cooperate.
    """

    cooperation: float
    all_or_none: float
    all_defect: float
    habit: np.ndarray


@njit(cache=True)
def _learn(pay, q, last, rate, explore, discount, rounds, skip, habits, rng):
    n = q.shape[0]
    states = q.shape[1]
    # How many of its situations each learner answers as the two habits do
    fits = np.zeros((2, n), dtype=np.int64)
    for h in range(2):
        for i in range(n):
            for s in range(states):
                fits[h, i] += (q[i, s, 1] > q[i, s, 0]) == (habits[h, s] == 1)
    # Rounds each situation was answered with cooperation, and since when
    willing = np.zeros(states)
    since = np.full((n, states), skip, dtype=np.int64)
    done = np.zeros(2, dtype=np.int64)
    for h in range(2):
        for i in range(n):
            done[h] += fits[h, i] == states
    total = last.sum()
    state = np.zeros(n, dtype=np.int64)
    for i in range(n):
        state[i] = last[i] * n + total - last[i]
    move = np.zeros(n, dtype=np.int64)
    cooperated = 0
    held = np.zeros(2, dtype=np.int64)
    for t in range(rounds):
        total = 0
        for i in range(n):
            u = rng.random()
            greedy = 1 if q[i, state[i], 1] > q[i, state[i], 0] else 0
            move[i] = 1 - greedy if u < explore / 2 else greedy
            total += move[i]
        if t >= skip:
            cooperated += total
            held[0] += done[0] == n
            held[1] += done[1] == n
        for i in range(n):
            a = move[i]
            k = total - a
            after = a * n + k
            best = max(q[i, after, 0], q[i, after, 1])
            s = state[i]
            was = q[i, s, 1] > q[i, s, 0]
            target = (1 - discount) * pay[a, k] + discount * best
            q[i, s, a] += rate * (target - q[i, s, a])
            now = q[i, s, 1] > q[i, s, 0]
            if was != now:
                if t >= skip:
                    if was:
                        willing[s] += t + 1 - since[i, s]
                    since[i, s] = t + 1
                for h in range(2):
                    done[h] -= fits[h, i] == states
                    fits[h, i] += 1 if now == (habits[h, s] == 1) else -1
                    done[h] += fits[h, i] == states
            state[i] = after
    for i in range(n):
        for s in range(states):
            if q[i, s, 1] > q[i, s, 0]:
                willing[s] += rounds - since[i, s]
    counted = rounds - skip
    return (
        cooperated / (counted * n),
        held[0] / counted,
        held[1] / counted,
        willing / (counted * n),
    )


def learn_together(
    game: Game,
    rate: float = 0.1,
    explore: float = 0.1,
    discount: float = 0.9,
    rounds: int = 1_000_000,
    seed: int = 0,
    start: Union[str, MemoryOne] = "random",
    skip: Optional[int] = None,
) -> LearningResult:
    """Let ``game.n`` independent Q-learners play each other for a long time.

    Each learner sees its own last move and how many co-players cooperated, and
    keeps exploring and learning at constant rates, so there is no final state:
    results are shares of time.

    Args:
        game: Stage game.
        rate: Learning rate.
        explore: Chance that a move is replaced by a coin flip.
        discount: Weight of the next round.
        rounds: Rounds to play.
        seed: Seed for everything random.
        start: ``"random"`` starts from values drawn between the lowest and
            highest payoff. A strategy starts every learner from the values it
            would have learned if everyone kept to that strategy. Comparing
            starts shows whether the run was long enough to forget them.
        skip: Rounds left out at the beginning, by default a tenth.
    """
    if not 0 < rate <= 1 or not 0 <= explore <= 1 or not 0 <= discount < 1:
        raise ValueError("rate, explore and discount must be shares; discount below 1")
    skip = rounds // 10 if skip is None else skip
    if not 0 <= skip < rounds:
        raise ValueError("skip must leave at least one round")
    n = game.n
    rng = np.random.default_rng(seed)
    if isinstance(start, MemoryOne):
        values = optimal_values(game, start, explore, discount).reshape(2 * n, 2)
        q = np.repeat(values[None], n, axis=0)
        last = np.full(n, int(start.first))
    elif start == "random":
        q = rng.uniform(game.table.min(), game.table.max(), (n, 2 * n, 2))
        last = rng.integers(0, 2, n)
    else:
        raise ValueError(f"start must be 'random' or a strategy, got {start!r}")
    habits = np.stack([h.table.reshape(-1) for h in (all_or_none(n), all_d(n))])
    cooperation, unanimous, defecting, willing = _learn(
        game.table, q, last, rate, explore, discount, rounds, skip, habits, rng
    )
    return LearningResult(cooperation, unanimous, defecting, willing.reshape(2, n))
