# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import re
import shutil
from pathlib import Path
from typing import Optional

from .clang_tidy import clean_clang_tidy_output
from .colour import bright
from .utils import FatalError, run_tool


# clang-apply-replacements falls back to a note's fix where --fix would not
def drop_note_fixes(exported: str) -> str:
    kept = []
    in_notes = False
    for line in exported.splitlines(keepends=True):
        if in_notes and len(line) - len(line.lstrip(' ')) > 4:
            continue
        in_notes = line.rstrip() == '    Notes:'
        if not in_notes:
            kept.append(line)
    return ''.join(kept)


def every_diagnostic_has_a_fix(exported: str) -> bool:
    lines = [line.strip() for line in exported.splitlines()]
    diagnostics = sum(1 for line in lines if line.startswith('- DiagnosticName:'))
    fixes = [line.split(':', 1)[1].strip() for line in lines if line.startswith('Replacements:')]
    return len(fixes) == diagnostics and '[]' not in fixes


# clang-tidy ends an exported fix at the first byte that is not utf-8, and writes U+FFFD there
def has_truncated_fix(exported: str) -> bool:
    return re.search(r'^\s*ReplacementText:.*\ufffd', exported, flags=re.MULTILINE) is not None


def applied_every_fix(fix_output: str) -> bool:
    m = re.fullmatch(r'clang-tidy\s+applied\s+([0-9]+)\s+of\s+([0-9]+)\s+(suggested\s+)?fixes[.]?', fix_output)
    return m is not None and m[1] == m[2]


def find_apply_replacements(version: tuple[int, int, int]) -> Optional[str]:
    for name in (rf'clang-apply-replacements-{version[0]}', 'clang-apply-replacements'):
        if shutil.which(name):
            return name
    return None


def apply_replacements(exe: str, directory: Path):
    """Applies the fixes in every .yaml file in a directory."""
    result = run_tool([exe, str(directory)])
    if result.returncode != 0:
        output = clean_clang_tidy_output(f'{result.stdout}\n{result.stderr}')
        details = f':\n{output}' if output else ''
        raise FatalError(rf"{bright(exe)} could not apply the fixes{details}")
