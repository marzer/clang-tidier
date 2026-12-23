# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

"""
Constants for various key paths.
"""

import os
import tempfile
from pathlib import Path

PACKAGE = Path(Path(__file__).resolve().parent)
"""The root directory of the package installation."""

SRC = Path(PACKAGE, r'..').resolve()
"""The root directory of repository's package sources."""

REPOSITORY = Path(SRC, r'..').resolve()
"""The root directory of the repository."""

# one user cannot write to a directory that another user created in /tmp
TEMP = Path(tempfile.gettempdir(), rf'clang-tidier-{os.getuid()}' if hasattr(os, 'getuid') else r'clang-tidier')
"""A temp directory shared by all instances of clang-tidier that a user runs."""
