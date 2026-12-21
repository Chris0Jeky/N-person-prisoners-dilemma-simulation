"""Social dilemmas at scale: games, repeated play, evolution and institutions.

The agent-based engine in :mod:`npdl.core` simulates one population move by
move. This package answers questions about the same dilemmas with exact
calculations where they exist and fast batched simulation where they do not:

=================================  ============================================
Module                             Question
=================================  ============================================
:mod:`npdl.social.games`           What kind of dilemma is this payoff table?
:mod:`npdl.social.repeated`        What happens when memory-one players repeat it?
:mod:`npdl.social.evolution`       Which behaviour does selection favour?
:mod:`npdl.social.institutions`    Do exit and punishment rescue cooperation?
:mod:`npdl.social.votes`           What if several co-players share one vote?
:mod:`npdl.social.networks`        Which networks favour cooperation?
:mod:`npdl.social.policies`        How does my own agent play?
=================================  ============================================
"""
