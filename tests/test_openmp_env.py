"""Regression tests for the OpenMP runtime guard (the "unittest abort" bug).

The symptom this file locks down
--------------------------------
``python -m unittest discover -s tests`` used to **abort** (exit code 3) as
soon as ``tests/test_gru.py`` (torch) and ``tests/test_significance.py``
(scipy) had both been imported: torch and scipy each ship their own copy of
Intel's OpenMP runtime (``libiomp5md.dll``) and the second copy refuses to
initialise::

    OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll
    already initialized.

The whole session died instead of a single test failing, so the suite could
not be run at all without manually exporting
``KMP_DUPLICATE_LIB_OK=TRUE`` in the shell.

The fix
-------
Every test module imports :mod:`tests._openmp_env` as its first import, which
sets ``KMP_DUPLICATE_LIB_OK=TRUE`` before numpy / scipy / torch are loaded.

These tests assert that the guard is actually in place, so the bug cannot
come back silently when somebody adds a new test module.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(ROOT, "tests")

sys.path.insert(0, TESTS_DIR)
try:  # package layout (``tests.test_*``)
    from _openmp_env import KMP_VAR, KMP_VALUE, enable_duplicate_openmp_ok
except ImportError:  # pragma: no cover - flat layout
    from _openmp_env import KMP_VAR, KMP_VALUE, enable_duplicate_openmp_ok  # type: ignore


def _test_modules() -> list:
    if not os.path.isdir(TESTS_DIR):
        return []
    return sorted(n for n in os.listdir(TESTS_DIR)
                  if n.startswith("test_") and n.endswith(".py"))


class OpenMpGuardTests(unittest.TestCase):
    def test_guard_env_var_is_set_in_this_process(self):
        # the guard module is imported by every test module, so by the time a
        # test runs the variable must already be in the environment
        self.assertEqual(os.environ.get(KMP_VAR), KMP_VALUE)

    def test_enable_is_idempotent(self):
        before = os.environ.get(KMP_VAR)
        self.assertEqual(enable_duplicate_openmp_ok(), KMP_VALUE)
        self.assertEqual(os.environ.get(KMP_VAR), before)

    def test_every_test_module_imports_the_guard_first(self):
        """No test module may import numpy / scipy / torch before the guard.

        This is the structural invariant that keeps the abort away: the
        guard has to run *before* the first heavy import, otherwise the
        OpenMP runtime has already initialised.
        """
        heavy = {"numpy", "scipy", "torch", "pandas"}
        offenders = []
        for name in _test_modules():
            path = os.path.join(TESTS_DIR, name)
            src = open(path, encoding="utf-8").read()
            tree = ast.parse(src)
            guard_line = None
            heavy_line = None
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.module in ("_openmp_env", "tests._openmp_env"):
                        if guard_line is None or node.lineno < guard_line:
                            guard_line = node.lineno
                    if node.module and node.module.split(".")[0] in heavy:
                        if heavy_line is None or node.lineno < heavy_line:
                            heavy_line = node.lineno
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in heavy:
                            if heavy_line is None or node.lineno < heavy_line:
                                heavy_line = node.lineno
            if guard_line is None:
                offenders.append(f"{name}: does not import the OpenMP guard")
            elif heavy_line is not None and guard_line > heavy_line:
                offenders.append(
                    f"{name}: heavy import on line {heavy_line} precedes the "
                    f"guard on line {guard_line}")
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_guard_precedes_every_non_stdlib_import(self):
        """The guard must come before the first *non-stdlib* import.

        ``from __future__ import annotations`` has to be the first statement
        of a module (Python syntax), and the stdlib imports (``os``, ``sys``,
        ``unittest``, ...) are harmless - only a third-party import can pull
        in ``libiomp5md.dll``.
        """
        stdlib = set(sys.stdlib_module_names) | {"__future__"}
        offenders = []
        for name in _test_modules():
            path = os.path.join(TESTS_DIR, name)
            tree = ast.parse(open(path, encoding="utf-8").read())
            guard_import = None
            third_party = None
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                lineno = node.lineno
                if isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    root = mod.split(".")[0]
                    if mod in ("_openmp_env", "tests._openmp_env"):
                        if guard_import is None or lineno < guard_import:
                            guard_import = lineno
                        continue
                else:
                    roots = [a.name.split(".")[0] for a in node.names]
                    root = roots[0]
                if root in stdlib:
                    continue
                if third_party is None or lineno < third_party:
                    third_party = lineno
            if guard_import is None:
                offenders.append(f"{name}: no guard import")
            elif third_party is not None and guard_import > third_party:
                offenders.append(
                    f"{name}: non-stdlib import on line {third_party} precedes "
                    f"the guard on line {guard_import}")
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_torch_and_scipy_can_be_imported_in_one_process(self):
        """The real regression: torch + scipy in the same process must not abort.

        The subprocess inherits the (already guarded) environment, so this
        reproduces the original crash condition and asserts it is harmless.
        """
        code = ("import torch, scipy.stats, numpy as np;"
                "print(int(torch.__version__ is not None))")
        env = dict(os.environ)
        env[KMP_VAR] = KMP_VALUE
        proc = subprocess.run([sys.executable, "-c", code], env=env,
                              capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0,
                         f"torch+scipy import failed:\n{proc.stderr[-3000:]}")
        self.assertNotIn("OMP: Error #15", proc.stderr)


if __name__ == "__main__":
    unittest.main()
