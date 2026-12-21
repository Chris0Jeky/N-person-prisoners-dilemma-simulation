"""Plug in any decision maker: a function, a script or a language model.

:func:`play` runs the vote game of :mod:`npdl.social.votes` one agent at a time.
An agent is any object with ``act(observation) -> sequence of moves``. The
observation is plain data and :meth:`Observation.to_dict` turns it into JSON, so
an agent can live behind an API. Nothing here calls one.

The same policies can be run with ``vote_size=1`` (the paper's pairwise voting),
``vote_size=N-1`` (neighbourhood voting) or anything between, which is the
comparison an agent study needs.
"""

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from npdl.social.votes import make_layout

MOVES = ("defect", "cooperate")


@dataclass(frozen=True)
class Observation:
    """What an agent knows before it votes.

    Attributes:
        player: This agent's index.
        round: Current round, from 0.
        players: Number of agents.
        groups: The co-players that share each of this agent's votes.
        received: For every past round, what each co-player did to this agent.
        own_votes: This agent's past votes, one list per round.
        payoffs: This agent's mean payoff per two-player game in each past round.
        rewards: The two-player payoffs R, S, T, P.
    """

    player: int
    round: int
    players: int
    groups: Tuple[Tuple[int, ...], ...]
    received: Tuple[Dict[int, str], ...]
    own_votes: Tuple[Tuple[str, ...], ...]
    payoffs: Tuple[float, ...]
    rewards: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serialisable data."""
        return {
            "player": self.player,
            "round": self.round,
            "players": self.players,
            "groups": [list(g) for g in self.groups],
            "received": [{str(k): v for k, v in r.items()} for r in self.received],
            "own_votes": [list(v) for v in self.own_votes],
            "payoffs": list(self.payoffs),
            "rewards": dict(self.rewards),
        }


class Policy:
    """Base class for decision makers. Subclass it or use :class:`FromFunction`."""

    def act(self, observation: Observation) -> Sequence[str]:
        """Return one move, "cooperate" or "defect", per entry of ``groups``."""
        raise NotImplementedError


class FromFunction(Policy):
    """Wrap a plain function of the observation."""

    def __init__(self, function: Callable[[Observation], Sequence[str]]):
        self.function = function

    def act(self, observation):
        """Call the wrapped function."""
        return self.function(observation)


class TitForTat(Policy):
    """Cooperate with each group as often as its members cooperated last round."""

    def __init__(self, explore: float = 0.0, seed: int = 0):
        self.explore = explore
        self.random = random.Random(seed)

    def act(self, observation):
        """Answer every group separately."""
        votes = []
        for group in observation.groups:
            share = 1.0
            if observation.received:
                last = observation.received[-1]
                share = sum(last[j] == "cooperate" for j in group) / len(group)
            chance = (1 - self.explore) * share + self.explore / 2
            votes.append(MOVES[self.random.random() < chance])
        return votes


class Always(Policy):
    """Make the same move whatever happens."""

    def __init__(self, move: str):
        if move not in MOVES:
            raise ValueError(f"move must be one of {MOVES}, got {move!r}")
        self.move = move

    def act(self, observation):
        """Repeat the fixed move."""
        return [self.move] * len(observation.groups)


@dataclass
class Transcript:
    """Everything that happened in a match.

    ``votes[t][i]`` holds agent ``i``'s votes in round ``t`` and ``payoffs[t][i]``
    its mean payoff per two-player game. ``invalid`` lists ``(round, player,
    answer)`` for answers replaced by ``on_invalid``.
    """

    vote_size: int
    votes: List[List[Tuple[str, ...]]] = field(default_factory=list)
    payoffs: List[List[float]] = field(default_factory=list)
    cooperation: List[List[float]] = field(default_factory=list)
    invalid: List[Tuple[int, int, str]] = field(default_factory=list)


def play(
    policies: Sequence[Policy],
    vote_size: int,
    rounds: int,
    rewards: Tuple[float, float, float, float] = (3.0, 0.0, 5.0, 1.0),
    memory: Optional[int] = None,
    on_invalid: Optional[str] = None,
) -> Transcript:
    """Let policies play the dilemma with ``vote_size`` co-players per vote.

    Votes are collected from everyone before any is revealed.

    Args:
        policies: One decision maker per agent.
        vote_size: 1 for pairwise voting, ``len(policies) - 1`` for neighbourhood.
        rounds: Rounds to play.
        rewards: R, S, T, P of the two-player game.
        memory: Past rounds shown to agents. ``None`` shows all of them.
        on_invalid: Move used when an agent's answer is not a valid list of
            votes. By default such an answer raises ``ValueError``.
    """
    agents = len(policies)
    layout = make_layout(agents, vote_size)
    groups = [
        tuple(
            tuple(int(j) for j in layout.peers[i][layout.block[i] == b])
            for b in range(layout.votes)
        )
        for i in range(agents)
    ]
    table = dict(zip("RSTP", map(float, rewards)))
    outcome = {
        ("cooperate", "cooperate"): table["R"],
        ("cooperate", "defect"): table["S"],
        ("defect", "cooperate"): table["T"],
        ("defect", "defect"): table["P"],
    }
    received: List[List[Dict[int, str]]] = [[] for _ in range(agents)]
    own: List[List[Tuple[str, ...]]] = [[] for _ in range(agents)]
    earned: List[List[float]] = [[] for _ in range(agents)]
    record = Transcript(vote_size)

    def recent(history):
        start = 0 if memory is None else max(len(history) - memory, 0)
        return tuple(history[start:])

    for t in range(rounds):
        votes: List[Tuple[str, ...]] = []
        for i, policy in enumerate(policies):
            answer = policy.act(
                Observation(
                    player=i,
                    round=t,
                    players=agents,
                    groups=groups[i],
                    received=recent(received[i]),
                    own_votes=recent(own[i]),
                    payoffs=recent(earned[i]),
                    rewards=table,
                )
            )
            valid = (
                not isinstance(answer, str)
                and isinstance(answer, Sequence)
                and len(answer) == len(groups[i])
                and all(v in MOVES for v in answer)
            )
            if not valid:
                if on_invalid is None:
                    raise ValueError(
                        f"agent {i} must return {len(groups[i])} moves from {MOVES}, "
                        f"got {answer!r}"
                    )
                record.invalid.append((t, i, repr(answer)))
                answer = [on_invalid] * len(groups[i])
            votes.append(tuple(answer))

        towards = [
            {j: votes[i][b] for b, group in enumerate(groups[i]) for j in group}
            for i in range(agents)
        ]
        for i in range(agents):
            seen = {j: towards[j][i] for j in range(agents) if j != i}
            received[i].append(seen)
            own[i].append(votes[i])
            earned[i].append(
                sum(outcome[towards[i][j], move] for j, move in seen.items())
                / (agents - 1)
            )
        record.votes.append(votes)
        record.payoffs.append([earned[i][-1] for i in range(agents)])
        record.cooperation.append(
            [
                sum(m == "cooperate" for m in towards[i].values()) / (agents - 1)
                for i in range(agents)
            ]
        )
    return record
