"""Every strategy of the reference engine: its name, its class and its settings.

This is the only list. The agent, the scenario runner, the logs and the analysis all
read it, so adding a strategy means one call of :func:`register_strategy`.
"""

from typing import Any, Callable, Dict, List, NamedTuple, Tuple

from npdl.core import learners, n_person_rl, strategies
from npdl.core.strategies import Strategy

#: Settings of the strategies below, with the values agents use unless told otherwise
DEFAULTS: Dict[str, Any] = {
    # Rules
    "cooperation_threshold": 0.5,
    "generosity": 0.05,
    "initial_move": "cooperate",
    "prob_coop": 0.5,
    # All learners
    "learning_rate": 0.1,
    "discount_factor": 0.9,
    "epsilon": 0.1,
    "state_type": "proportion_discretized",
    # Single learners
    "increase_rate": 0.1,
    "decrease_rate": 0.05,
    "beta": 0.01,
    "optimistic_learning_rate": None,
    "pessimistic_learning_rate": None,
    "alpha_win": 0.05,
    "alpha_lose": 0.2,
    "alpha_avg": 0.01,
    "win_learning_rate": None,
    "lose_learning_rate": None,
    "exploration_constant": 2.0,
    "N": None,  # group size, for the n_person learners
}


class StrategyEntry(NamedTuple):
    """What the engine needs to know about a strategy.

    Attributes:
        create: Builds one from its settings.
        settings: Settings that agents and scenario files pass on to it, with the
            values in ``DEFAULTS`` or else its own.
        learns: Whether it is told the reward of every round.
    """

    create: Callable[..., Strategy]
    settings: Tuple[str, ...] = ()
    learns: bool = False


STRATEGIES: Dict[str, StrategyEntry] = {}


def register_strategy(
    name: str,
    create: Callable[..., Strategy],
    settings: Tuple[str, ...] = (),
    learns: bool = False,
) -> None:
    """Make a strategy available to agents and scenario files under ``name``."""
    if name in STRATEGIES:
        raise ValueError(f"strategy {name!r} is already registered")
    STRATEGIES[name] = StrategyEntry(create, tuple(settings), learns)


def find_strategy(name: str) -> StrategyEntry:
    """Look up a strategy, naming the alternatives if there is none."""
    if name not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy type: {name}; choose from {', '.join(STRATEGIES)}"
        )
    return STRATEGIES[name]


def create_strategy(strategy_type: str, **settings) -> Strategy:
    """Build a strategy from its name and settings."""
    return find_strategy(strategy_type).create(**settings)


def is_learner(name: str) -> bool:
    """Whether a strategy learns from rewards. False for names not listed."""
    if name == "true_pairwise_q_learning":  # plays individual games without a Strategy
        return True
    return name in STRATEGIES and STRATEGIES[name].learns


_Entries = List[Tuple[str, Callable[..., Strategy], Tuple[str, ...]]]

_RULES: _Entries = [
    ("random", strategies.RandomStrategy, ()),
    ("always_cooperate", strategies.AlwaysCooperateStrategy, ()),
    ("always_defect", strategies.AlwaysDefectStrategy, ()),
    ("tit_for_tat", strategies.TitForTatStrategy, ("cooperation_threshold",)),
    ("proportional_tit_for_tat", strategies.ProportionalTitForTatStrategy, ()),
    ("tit_for_two_tats", strategies.TitForTwoTatsStrategy, ()),
    ("generous_tit_for_tat", strategies.GenerousTitForTatStrategy, ("generosity",)),
    ("suspicious_tit_for_tat", strategies.SuspiciousTitForTatStrategy, ()),
    ("pavlov", strategies.PavlovStrategy, ("initial_move",)),
    ("randomprob", strategies.RandomProbStrategy, ("prob_coop",)),
]

_Q = ("learning_rate", "discount_factor", "epsilon", "state_type")
_WOLF = ("alpha_win", "alpha_lose", "alpha_avg")
_LEARNERS: _Entries = [
    ("q_learning", learners.QLearningStrategy, _Q),
    ("q_learning_adaptive", learners.AdaptiveQLearningStrategy, _Q),
    (
        "lra_q",
        learners.LRAQLearningStrategy,
        (*_Q, "increase_rate", "decrease_rate"),
    ),
    (
        "hysteretic_q",
        learners.HystereticQLearningStrategy,
        (*_Q, "beta", "optimistic_learning_rate", "pessimistic_learning_rate"),
    ),
    (
        "wolf_phc",
        learners.WolfPHCStrategy,
        (*_Q, *_WOLF, "win_learning_rate", "lose_learning_rate"),
    ),
    (
        "ucb1_q",
        learners.UCB1QLearningStrategy,
        ("learning_rate", "discount_factor", "state_type", "exploration_constant"),
    ),
    ("n_person_q_learning", n_person_rl.NPersonQLearning, (*_Q, "N")),
    ("n_person_hysteretic_q", n_person_rl.NPersonHystereticQ, (*_Q, "N", "beta")),
    ("n_person_wolf_phc", n_person_rl.NPersonWolfPHC, (*_Q, "N", *_WOLF)),
]

for _name, _create, _settings in _RULES:
    register_strategy(_name, _create, _settings)
for _name, _create, _settings in _LEARNERS:
    register_strategy(_name, _create, _settings, learns=True)
