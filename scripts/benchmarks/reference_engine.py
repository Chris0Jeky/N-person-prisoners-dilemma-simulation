"""Time the reference engine on fixed workloads and fingerprint its results.

    PYTHONPATH=. python scripts/benchmarks/reference_engine.py

Run it on two commits to compare them. Equal fingerprints mean the moves,
payoffs, scores, Q-tables, memories and random-number state all match.
"""

import hashlib
import logging
import platform
import random
import time

import numpy as np

from npdl.core.agents import Agent
from npdl.core.environment import Environment
from npdl.core.utils import create_payoff_matrix

STRATEGIES = [
    "tit_for_tat",
    "q_learning",
    "always_defect",
    "pavlov",
    "proportional_tit_for_tat",
    "hysteretic_q",
    "tit_for_two_tats",
    "suspicious_tit_for_tat",
    "generous_tit_for_tat",
    "wolf_phc",
    "ucb1_q",
    "lra_q",
    "q_learning_adaptive",
    "always_cooperate",
    "random",
]

WORKLOADS = [
    ("pairwise", 30, 200, "fully_connected", {}),
    ("pairwise", 100, 200, "fully_connected", {}),
    ("pairwise", 300, 50, "fully_connected", {}),
    ("neighborhood", 100, 200, "fully_connected", {}),
    ("neighborhood", 200, 200, "small_world", {"k": 6, "beta": 0.2}),
]


def run(mode, num_agents, rounds, network, params, seed=1):
    """Return (seconds, fingerprint) for one workload."""
    random.seed(seed)
    np.random.seed(seed)
    agents = [
        Agent(i, strategy=STRATEGIES[i % len(STRATEGIES)]) for i in range(num_agents)
    ]
    env = Environment(
        agents,
        create_payoff_matrix(num_agents),
        network,
        params,
        interaction_mode=mode,
    )
    start = time.perf_counter()
    results = env.run_simulation(rounds)
    seconds = time.perf_counter() - start
    state = (
        [(r["moves"], r["payoffs"]) for r in results],
        [(a.score, a.q_values, list(a.memory)) for a in agents],
        random.getstate(),
    )
    return seconds, hashlib.sha256(repr(state).encode()).hexdigest()[:16]


def main():
    """Print the best of three timings per workload."""
    logging.disable(logging.CRITICAL)
    print(f"Python {platform.python_version()}, numpy {np.__version__}")
    for workload in WORKLOADS:
        timings = [run(*workload) for _ in range(3)]
        mode, num_agents, rounds, network, _ = workload
        print(
            f"{mode:12} N={num_agents:<4} rounds={rounds:<4} {network:16} "
            f"{min(t for t, _ in timings) * 1000:8.1f} ms  {timings[0][1]}"
        )


if __name__ == "__main__":
    main()
