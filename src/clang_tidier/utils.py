# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import contextlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import misk

from . import paths
from .colour import bright

IS_WINDOWS = platform.system() == r'Windows' or os.name == r'nt'


class FatalError(Exception):
    """An error the user can act on. It is printed without a traceback."""


def error(text):
    print(rf"{bright('error:', 'red')} {text}", file=sys.stderr)


def warning(text):
    print(rf"{bright('warning:', 'yellow')} {text}")


def run_tool(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, encoding='utf-8', errors='replace', capture_output=True, check=False)


def find_upwards(name: str, files=True, directories=False, start_dir: Optional[Path] = None) -> Optional[Path]:
    start_dir = (Path.cwd() if start_dir is None else start_dir).resolve()
    for dir in (start_dir, *start_dir.parents):
        candidate = dir / name
        if (files and candidate.is_file()) or (directories and candidate.is_dir()):
            return candidate
    return None


def normalize_path(p: Path, relative_to: Optional[Path] = None, relative=False) -> Path:
    p = misk.coerce_path(p).resolve()
    if not relative:
        return p
    relative_to = misk.coerce_path(Path.cwd() if relative_to is None else relative_to).resolve()
    try:
        return Path(os.path.relpath(str(p), str(relative_to)))
    except ValueError:
        return p


@contextlib.contextmanager
def scratch_directory() -> Iterator[Path]:
    try:
        paths.TEMP.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix='run_', dir=str(paths.TEMP)))
    except OSError as err:
        raise FatalError(rf"could not create a directory in {bright(paths.TEMP)}: {err}") from err
    try:
        yield directory
    finally:
        shutil.rmtree(str(directory), ignore_errors=True)
