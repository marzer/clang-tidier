# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import os
import shutil
import subprocess
from pathlib import Path

from .colour import bright
from .utils import find_upwards, warning


def ignored_sources(repository: Path, sources: list[Path]) -> set[Path]:
    result = subprocess.run(
        ['git', 'check-ignore', '--stdin', '-z'],
        cwd=repository,
        input=b'\0'.join(os.fsencode(source) for source in sources),
        capture_output=True,
        check=False,
    )
    # git exits with 1 if it ignores none of them
    if result.returncode not in (0, 1):
        message = result.stderr.decode('utf-8', errors='replace').strip()
        warning(rf".gitignore rules may not be respected in {bright(repository)}: {message}")
    return {Path(os.fsdecode(path)) for path in result.stdout.split(b'\0') if path}


def without_ignored(sources: list[Path]) -> list[Path]:
    """Removes the sources that git ignores."""
    dot_git = {dir: find_upwards('.git', directories=True, start_dir=dir) for dir in {s.parent for s in sources}}
    repositories: dict[Path, list[Path]] = {}
    for source in sources:
        found = dot_git[source.parent]
        if found is not None:
            repositories.setdefault(found.parent, []).append(source)
    if not repositories:
        return sources
    if shutil.which('git') is None:
        warning(
            rf"detected a git repository but could not detect {bright('git')}; .gitignore rules will not be respected"
        )
        return sources
    ignored = set().union(*(ignored_sources(*repository) for repository in repositories.items()))
    return [source for source in sources if source not in ignored]
