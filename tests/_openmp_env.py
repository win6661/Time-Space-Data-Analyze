"""Make the Intel OpenMP runtime safe to load twice in one process.

Why this file exists
--------------------
``numpy``/``scipy`` (Anaconda MKL) and ``torch`` (PyTorch CPU) each ship
their **own** copy of Intel's OpenMP runtime, ``libiomp5md.dll``.  When both
are loaded into the *same* process the second one refuses to initialise and
the interpreter dies with::

    OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll
    already initialized.

which aborts the whole test session (``python -m unittest discover -s tests``
exits with code 3) instead of failing a single test.

The fix
-------
Intel documents ``KMP_DUPLICATE_LIB_OK=TRUE`` as the (unsupported but
deterministic) escape hatch for exactly this situation: it lets the second
copy of the runtime initialise instead of aborting the process.  It has to be
set **before** either library is imported, because the check happens inside
the DLL's initialiser.

``python -m unittest discover -s tests`` does *not* import ``tests/__init__.py``
(``discover`` treats ``-s tests`` as the top level directory, so the modules
are imported as top level modules ``test_core``, ``test_gru``, ... and the
package ``__init__`` is never executed).  The earliest point that is imported
by *every* test module is therefore used instead: this module.

Every test module imports it as its **first** import, before ``numpy``,
``scipy`` or ``torch``.  ``import _openmp_env`` is a no-op after the first
time, so the cost is one dictionary lookup.
"""
from __future__ import annotations

import os

#: the environment variable Intel's OpenMP runtime reads
KMP_VAR = "KMP_DUPLICATE_LIB_OK"

#: the value that turns the "duplicate runtime" abort into a warning
KMP_VALUE = "TRUE"


def enable_duplicate_openmp_ok() -> str:
    """Allow two OpenMP runtimes in one process (idempotent).

    Uses ``setdefault`` so an explicit value from the environment always wins
    - a user who deliberately sets ``KMP_DUPLICATE_LIB_OK=FALSE`` gets exactly
    what they asked for.
    """
    os.environ.setdefault(KMP_VAR, KMP_VALUE)
    return os.environ[KMP_VAR]


enable_duplicate_openmp_ok()
