"""Closed-form reference oracles for the power-integrity engines.

One function per closed form. Each docstring states the formula, its assumptions, its source and whether it is
verified. ``export`` writes oracle curves as CSV fixtures with a JSON sidecar;
``cases`` defines the committed fixtures. Regenerate with::

    cd tests && uv run python -m pi_oracles
"""

__version__ = "0.1.0"
