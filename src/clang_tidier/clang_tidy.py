# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import json
import re
import shutil
from pathlib import Path
from typing import NamedTuple, Optional

from .colour import bright
from .utils import FatalError, run_tool

ANSI_ESCAPE_CODES = re.compile(r'(?:\x1B[@-_]|[\x80-\x9F])[0-?]*[ -/]*[@-~]')


class ClangTidy(NamedTuple):
    exe: str
    version: tuple[int, int, int]  # (0, 0, 0) if unknown

    @property
    def label(self) -> str:
        return rf'clang-tidy-{self.version[0]}' if self.version[0] else self.exe


def clean_clang_tidy_output(s: Optional[str]) -> str:
    if s is None:
        return ''

    # fix windows nonsense
    s = str(s).replace("\r\n", "\n")

    # strip away ansi nonsense
    s = ANSI_ESCAPE_CODES.sub('', s)

    # strip "XXXXXX warnings/errors generated."
    s = re.sub(r'[0-9]+ (?:warning|error)s? (?:and [0-9]+ (?:warning|error)s? )?generated[.]?', r'', s)

    # strip "error while processing XXXXXXX"
    s = re.sub(r'[Ee]rror while processing [./a-zA-Z0-9_+-]+[.]', r'', s)

    return s.strip()


def parse_clang_tidy_version(output: str) -> Optional[tuple[int, int, int]]:
    m = re.search(r'\b[vV]?([0-9]+?)[.]([0-9]+?)(?:[.]([0-9]+?))?\b', clean_clang_tidy_output(output))
    if m is None:
        return None
    return (int(m[1]), int(m[2]), int(m[3]) if m[3] is not None else 0)


def query_clang_tidy_version(exe: str) -> Optional[tuple[int, int, int]]:
    try:
        return parse_clang_tidy_version(run_tool([exe, '--version']).stdout)
    except OSError:
        return None


def find_clang_tidy() -> ClangTidy:
    versions = {'clang-tidy': (0, 0, 0), **{rf'clang-tidy-{i}': (i, 0, 0) for i in range(50, 6, -1)}}
    for exe, version in versions.items():
        if shutil.which(exe):
            return ClangTidy(exe, query_clang_tidy_version(exe) or version)
    raise FatalError(rf"could not detect {bright('clang-tidy')}")


def make_clang_tidy_command(
    exe: str,
    version: tuple[int, int, int],
    compile_db: Path,
    source: Path,
    fix: bool = False,
    plugins=(),
    export_fixes: Optional[Path] = None,
    header_filters=(),
) -> list[str]:
    return (
        [
            exe,
            rf'-p={compile_db.parent}',
            '--quiet',
            '--warnings-as-errors=-*',  # none
            '--extra-arg=-D__clang_tidy__',
        ]
        + (['--use-color=false'] if version[0] >= 12 else [])
        + (['--allow-no-checks'] if version[0] >= 19 else [])
        + (['--fix'] if fix else [])
        + ([rf'--export-fixes={export_fixes}'] if export_fixes is not None else [])
        + list(header_filters)
        + [rf'--load={p}' for p in plugins]
        + [str(source)]
    )


# clang-tidy 19.1.0 to 20.1.2 read the header filters from the wrong .clang-tidy
def misreads_header_filters(version: tuple[int, int, int]) -> bool:
    return (19, 0, 0) <= version < (20, 1, 3)


def header_filter_args(dumped_config: str) -> list[str]:
    args = []
    for key, flag in (('HeaderFilterRegex', 'header-filter'), ('ExcludeHeaderFilterRegex', 'exclude-header-filter')):
        m = re.search(rf'^{key}:[ \t]*(.*?)[ \t]*$', dumped_config, flags=re.MULTILINE)
        if m is None:
            continue
        value = m[1]
        if len(value) > 1 and value[0] == value[-1] == "'":
            value = value[1:-1].replace("''", "'")
        elif len(value) > 1 and value[0] == value[-1] == '"':
            try:
                value = json.loads(value)
            except ValueError:
                continue
        args.append(rf'--{flag}={value}')
    return args
