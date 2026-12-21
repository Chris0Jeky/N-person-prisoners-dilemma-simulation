"""How many people share one vote? From pairwise to neighbourhood play.

The paper compares two ways to play an N-person dilemma. In pairwise voting an
agent makes a separate move towards every other agent. In neighbourhood voting
it makes one move that everyone receives. Payoffs are the same in both: the
neighbourhood payoff is the average over ``N - 1`` two-player games. What changes
is how finely an agent can aim.

This module makes that a dial. Each agent splits its co-players into blocks of
``vote_size`` and casts one vote per block, answering what that block did to it.
``vote_size = 1`` is pairwise voting, ``vote_size = N - 1`` neighbourhood voting,
and everything between is new ground.

:func:`expected_cooperation` is exact for proportional Tit-for-Tat, whose
expected votes follow a linear recursion. :func:`simulate_votes` samples any mix
of rules, Q-learners included, over many replicates at once.
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

RULES = ("tft", "threshold", "cooperate", "defect", "random", "q_learning")


@dataclass(frozen=True)
class Voter:
    """How one agent decides each of its votes.

    Args:
        rule: ``"tft"`` cooperates with the share of the block that cooperated
            with it (the paper's TFT in both modes). ``"threshold"`` cooperates
            if at least ``threshold`` of the block did. ``"q_learning"`` learns a
            separate table per vote. ``"cooperate"``, ``"defect"`` and
            ``"random"`` ignore what they see.
        explore: Chance of a coin flip instead of the rule. 0.1 gives the paper's
            TFT-E.
        generosity: Chance that a TFT vote forgives when the rule says defect.
        threshold: Share used by the threshold rule.
        learning_rate: Q-learning step size.
        discount: Q-learning discount factor.
    """

    rule: str
    explore: float = 0.0
    generosity: float = 0.0
    threshold: float = 0.5
    learning_rate: float = 0.1
    discount: float = 0.9

    def __post_init__(self):
        if self.rule not in RULES:
            raise ValueError(f"unknown rule {self.rule!r}; choose from {RULES}")
        for name in ("explore", "generosity"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be a probability")


class Layout(NamedTuple):
    """Who shares whose vote.

    ``peers[i]`` lists agent ``i``'s co-players, block after block, ``block[i]``
    the block each belongs to, ``starts`` where blocks begin, and ``back[i]`` the
    block in which each of those co-players keeps ``i``.
    """

    peers: np.ndarray
    block: np.ndarray
    starts: np.ndarray
    back: np.ndarray

    @property
    def votes(self) -> int:
        """Votes each agent casts per round."""
        return len(self.starts)


def make_layout(
    agents: int, vote_size: int, rng: Optional[np.random.Generator] = None
) -> Layout:
    """Split every agent's co-players into blocks of ``vote_size``.

    Without ``rng`` agents sit on a ring and group co-players by distance, which
    treats every agent alike. With ``rng`` each agent's blocks are random. If
    ``vote_size`` does not divide ``agents - 1`` the last block is smaller.
    """
    if agents < 2:
        raise ValueError("at least two agents are needed")
    if not 1 <= vote_size <= agents - 1:
        raise ValueError(f"vote_size must be in 1..{agents - 1}, got {vote_size}")
    peers = (np.arange(agents)[:, None] + np.arange(1, agents)) % agents
    if rng is not None:
        peers = rng.permuted(peers, axis=1)
    block = np.broadcast_to(np.arange(agents - 1) // vote_size, peers.shape)
    holds = np.zeros((agents, agents), dtype=int)
    holds[np.arange(agents)[:, None], peers] = block
    back = holds[peers, np.arange(agents)[:, None]]
    return Layout(peers, block, np.arange(0, agents - 1, vote_size), back)


#: Perfect difference sets: every pair of agents shares exactly one block
_LINES = {7: (0, 1, 3), 13: (0, 1, 3, 9), 21: (0, 1, 4, 14, 16)}


def make_mutual_layout(agents: int) -> Layout:
    """Blocks in which people who share my vote also share theirs.

    Agents are the points of a finite projective plane and blocks its lines, so
    any two agents meet in exactly one block. Each block is then a separate
    repeated game between ``vote_size + 1`` players with one move each, which is
    what :mod:`npdl.social.repeated` solves. Such planes exist for 7 agents
    (two co-players per vote), 13 (three) and 21 (four).
    """
    if agents not in _LINES:
        raise ValueError(f"mutual blocks need {sorted(_LINES)} agents, got {agents}")
    base = _LINES[agents]
    size = len(base) - 1
    peers = np.empty((agents, agents - 1), dtype=int)
    for i in range(agents):
        lines = [[(i - own + b) % agents for b in base] for own in base]
        peers[i] = [j for line in lines for j in line if j != i]
    block = np.broadcast_to(np.arange(agents - 1) // size, peers.shape)
    holds = np.zeros((agents, agents), dtype=int)
    holds[np.arange(agents)[:, None], peers] = block
    back = holds[peers, np.arange(agents)[:, None]]
    return Layout(peers, block, np.arange(0, agents - 1, size), back)


def _linear_rule(voter: Voter) -> Tuple[float, float]:
    """Expected vote as ``gain * observed share + constant``."""
    coin = voter.explore / 2
    if voter.rule == "tft":
        steady = 1 - voter.explore
        return steady * (1 - voter.generosity), steady * voter.generosity + coin
    fixed = {"cooperate": 1.0, "defect": 0.0, "random": 0.5}
    if voter.rule in fixed:
        return 0.0, (1 - voter.explore) * fixed[voter.rule] + coin
    raise ValueError(f"no exact solution for rule {voter.rule!r}; simulate it")


def expected_cooperation(
    voters: Sequence[Voter],
    vote_size: int,
    rounds: Optional[int] = None,
    layout: Optional[Layout] = None,
    count_self: bool = False,
) -> np.ndarray:
    """Exact expected cooperation of each agent.

    A TFT vote is cast with the share of its block that cooperated, so expected
    votes depend linearly on expected votes one round earlier. No sampling and no
    mean-field approximation is involved.

    Args:
        voters: One rule per agent: tft, cooperate, defect or random.
        vote_size: Co-players per vote.
        rounds: Return the first ``rounds`` rounds, shape ``(rounds, agents)``.
            By default return the long-run limit, shape ``(agents,)``.
        layout: Blocks to use. Defaults to the ring layout.
        count_self: Count the agent's own last vote in the share it answers, as
            the paper's neighbourhood code does.
    """
    agents = len(voters)
    layout = layout or make_layout(agents, vote_size)
    votes = layout.votes
    sizes = np.diff(np.append(layout.starts, agents - 1))
    gain, constant = np.array([_linear_rule(v) for v in voters]).T

    rows = (np.arange(agents)[:, None] * votes + layout.block).ravel()
    cols = (layout.peers * votes + layout.back).ravel()
    heads = sizes + count_self
    weights = (gain[:, None] / heads[layout.block]).ravel()
    dimension = agents * votes
    step = sparse.csr_matrix((weights, (rows, cols)), shape=(dimension, dimension))
    if count_self:
        step = step + sparse.diags((gain[:, None] / heads).ravel())
    offset = np.repeat(constant, votes)

    def per_agent(x):
        return x.reshape(agents, votes) @ sizes / (agents - 1)

    first = np.array(
        [
            (1 - v.explore) * {"defect": 0.0, "random": 0.5}.get(v.rule, 1.0)
            + v.explore / 2
            for v in voters
        ]
    )
    now = np.repeat(first, votes)
    if rounds is not None:
        out = np.empty((rounds, agents))
        for t in range(rounds):
            out[t] = per_agent(now)
            now = step @ now + offset
        return out
    if gain.max() == 1:
        # Votes that never meet noise or a fixed player keep their starting
        # value, so the limit is not the solution of a regular linear system.
        for _ in range(200_000):
            later = step @ now + offset
            if np.abs(later - now).max() < 1e-13:
                break
            now = later
        return per_agent(now)
    system = sparse.identity(dimension, format="csc") - step.tocsc()
    return per_agent(np.atleast_1d(spsolve(system, offset)))


@dataclass
class VoteResult:
    """Sampled play.

    Attributes:
        cooperation: Share of co-players each agent cooperated with, averaged
            over the rounds of each window; shape ``(windows, replicates, agents)``.
        payoff: Mean payoff per two-player game, same shape.
        window: Rounds per window.
    """

    cooperation: np.ndarray
    payoff: np.ndarray
    window: int


def simulate_votes(
    voters: Sequence[Voter],
    vote_size: int,
    rounds: int,
    replicates: int = 100,
    seed: int = 0,
    window: int = 1,
    payoffs: Tuple[float, float, float, float] = (3.0, 0.0, 5.0, 1.0),
    random_layout: bool = False,
    count_self: bool = False,
) -> VoteResult:
    """Play the dilemma with ``vote_size`` co-players sharing each vote.

    Every replicate is an independent population; they are advanced together as
    arrays. Learners use a table per vote with states (own last vote, nobody /
    some / everybody in the block cooperated) and learn from the mean payoff
    against that block.

    Args:
        voters: One :class:`Voter` per agent.
        vote_size: 1 for pairwise voting, ``agents - 1`` for neighbourhood.
        rounds: Rounds to play; a trailing partial window is dropped.
        replicates: Independent populations.
        seed: Seed of the generator that drives everything.
        window: Average results over this many rounds.
        payoffs: R, S, T, P of the two-player game.
        random_layout: Use one random block layout instead of the ring.
        count_self: Count the agent's own last vote in the share that TFT and
            threshold voters answer.
    """
    if rounds < window or window < 1:
        raise ValueError("rounds must cover at least one window of positive length")
    agents = len(voters)
    rng = np.random.default_rng(seed)
    layout = make_layout(agents, vote_size, rng if random_layout else None)
    votes = layout.votes
    sizes = np.diff(np.append(layout.starts, agents - 1))
    R, S, T, P = payoffs

    rule = np.array([v.rule for v in voters])
    explore = np.array([v.explore for v in voters])[None, :, None]
    threshold = np.array([v.threshold for v in voters])[None, :, None]
    generosity = np.array([v.generosity for v in voters])[None, :, None]
    is_tft = (rule == "tft")[None, :, None]
    is_threshold = (rule == "threshold")[None, :, None]
    fixed = np.select(
        [rule == "cooperate", rule == "defect", rule == "random"], [1.0, 0.0, 0.5], 0.0
    )[None, :, None]
    first = np.where(np.isin(rule, ["tft", "threshold"]), 1.0, fixed[0, :, 0])
    learners = np.flatnonzero(rule == "q_learning")
    shape = (replicates, agents, votes)

    q = np.zeros((replicates, len(learners), votes, 6, 2))
    state = np.zeros((replicates, len(learners), votes), dtype=np.int64)
    alpha = np.array([voters[int(i)].learning_rate for i in learners])[None, :, None]
    gamma = np.array([voters[int(i)].discount for i in learners])[None, :, None]

    def greedy(table_row):
        # Ties are broken at random, so zero initial values do not favour an action
        diff = table_row[..., 1] - table_row[..., 0]
        return np.where(diff == 0, 0.5, (diff > 0).astype(float))

    def cast(wish):
        wish = (1 - explore) * wish + explore / 2
        return rng.random(shape) < wish

    wish = np.broadcast_to(first[None, :, None], shape).copy()
    if len(learners):
        wish[:, learners] = 0.5
    vote = cast(wish)

    windows = rounds // window
    cooperation = np.zeros((windows, replicates, agents))
    earned = np.zeros((windows, replicates, agents))
    for t in range(windows * window):
        received = np.add.reduceat(
            vote[:, layout.peers, layout.back].astype(np.int64), layout.starts, axis=2
        )
        share = received / sizes
        # Mean payoff against each block: linear in the share that cooperated
        gained = np.where(vote, S + (R - S) * share, P + (T - P) * share)
        cooperation[t // window] += vote @ sizes / (agents - 1)
        earned[t // window] += gained @ sizes / (agents - 1)

        seen = (received + vote) / (sizes + 1) if count_self else share
        forgiving = seen + generosity * (1 - seen)
        wish = np.where(
            is_tft, forgiving, np.where(is_threshold, seen >= threshold, fixed)
        )
        if len(learners):
            level = np.where(received == 0, 0, np.where(received == sizes, 2, 1))
            own = vote[:, learners].astype(np.int64)
            after = 3 * own + level[:, learners]
            row_after = np.take_along_axis(q, after[..., None, None], axis=3)[
                :, :, :, 0
            ]
            target = gained[:, learners] + gamma * row_after.max(-1)
            r_, i_, v_ = np.ogrid[:replicates, : len(learners), :votes]
            q[r_, i_, v_, state, own] += alpha * (target - q[r_, i_, v_, state, own])
            state = after
            wish[:, learners] = greedy(q[r_, i_, v_, state])
        vote = cast(wish)
    return VoteResult(cooperation / window, earned / window, window)
