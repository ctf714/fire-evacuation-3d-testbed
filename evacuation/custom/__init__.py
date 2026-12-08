"""Multi-contributor custom evacuation algorithm plugin directory.

Drop any ``<your_algo>.py`` module into this directory and decorate your
``EvacuationAlgorithm`` subclass with ``@register_algorithm``. It will be
discovered automatically at startup with zero merge conflicts between PRs.
"""
from __future__ import annotations
