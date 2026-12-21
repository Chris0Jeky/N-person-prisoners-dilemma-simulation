"""
Core components for N-Person Prisoner's Dilemma simulation.

This module contains the fundamental classes and functions for
agents, environment, and utility functions.
"""

# W3-consolidated tournament agents (ported exactly from the versioned
# 3-person experiments); imported as submodules to keep this surface additive.
from . import modular_agents, modular_strategies, tournament_agents

# Make key components available at package level
from .agents import Agent, Strategy, create_strategy
from .environment import Environment
from .registry import STRATEGIES, register_strategy

__all__ = [
    "Agent",
    "Strategy",
    "STRATEGIES",
    "create_strategy",
    "register_strategy",
    "Environment",
    "tournament_agents",
    "modular_agents",
    "modular_strategies",
]
