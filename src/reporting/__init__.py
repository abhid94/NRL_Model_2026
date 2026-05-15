"""Reporting & briefing layer.

Builds the matchup feature pack, the amplifier formula, the 4 round-wide
slates, and the HTML brief that consumes them. Strictly read-only against
the project DB and feature stores — never mutates training data.
"""
