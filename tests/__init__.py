"""Test package marker.

Besides turning ``tests/`` into a regular package (so that ``pytest`` and
``python -m unittest discover`` from the repository root import the test
modules as ``tests.test_*``), this module is the **first** code that runs
inside the test process and therefore the earliest possible place to make the
Intel OpenMP runtime safe.

``python -m unittest discover -s tests`` treats ``-s tests`` as the *top level*
directory, so it imports the test modules as top level modules (``test_core``,
``test_gru``, ...) and never executes this file.  That is why every test
module additionally imports :mod:`tests._openmp_env` as its very first import
- the two together cover both discovery styles.
"""
from __future__ import annotations

try:  # package import (``tests._openmp_env``)
    from ._openmp_env import enable_duplicate_openmp_ok
except ImportError:  # pragma: no cover - flat import (``_openmp_env``)
    from _openmp_env import enable_duplicate_openmp_ok  # type: ignore

enable_duplicate_openmp_ok()
