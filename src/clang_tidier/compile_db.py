# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import json
import re
import subprocess
from pathlib import Path
from typing import Optional

from . import utils
from .colour import bright
from .utils import FatalError, find_upwards, warning

EXTERNAL_SOURCE = re.compile(
    r'^/tmp/|^/var/tmp/|[/\\]_deps[/\\]|/fsw-cmake/embedded_files/[a-zA-Z0-9_]+[.][ch](?:pp|xx|c|h)?$'
)
CMAKE_PCH_NAME = r'cmake[_-]pch[.]h(?:xx|pp|\+\+|h)?'


def path_ending_in(name: str) -> str:
    # cmake quotes a path with a space in it
    return rf'(?:"(?:[^"]*[/\\])?{name}"|(?:[^\s"]*[/\\])?{name})(?=\s|$)'


CMAKE_PCH_INCLUDE = re.compile(rf'-Xclang\s+-include-pch\s+-Xclang\s+({path_ending_in(CMAKE_PCH_NAME + r"[.]pch")})')
CMAKE_PCH_HEADER_INCLUDE = re.compile(rf'(?<!\S)(-include\s+(?:-Xclang\s+)?)({path_ending_in(CMAKE_PCH_NAME)})')
CMAKE_PCH_SOURCE = re.compile(rf'[/\\]{CMAKE_PCH_NAME}[.]c(?:xx|pp|\+\+|c)?$')
SYSTEM_HEADER_PRAGMA = re.compile(
    rb'^[ \t]*#[ \t]*pragma[ \t]+(?:(?:clang|GCC)[ \t]+)?system_header\b[^\r\n]*', re.MULTILINE
)
REST_OF_ARG = r'(?:"[^"]*"|[^\s"])*'
UNWANTED_ARGS = re.compile(
    r'(?<!\S)(?:'
    + '|'.join(
        (
            rf'-Wl,{REST_OF_ARG}',
            rf'-fsanitize{REST_OF_ARG}',
            rf'-f(?:no-)?time-trace{REST_OF_ARG}',
            rf'-f(?:no-)?pch-(?:instantiate-templates|debuginfo|codegen|preprocess|validate-input-files-content){REST_OF_ARG}',
            rf'-static-asan{REST_OF_ARG}',
            rf'-g(?:gdb|btf|dwarf){REST_OF_ARG}',
            r'-s',
            # clang-tidy would overwrite the dependency file of the build
            rf'-Wp,-MM?D,{REST_OF_ARG}',
            # -Wa, and -Wp, are not warnings, and -Wp, can define macros
            rf'-W(?:no-)?(?:error=)?[a-z](?!,){REST_OF_ARG}',
        )
    )
    + r')(?!\S)'
)


def find_compile_db(cwd: Path) -> Optional[Path]:
    for dir in (cwd, *sorted(cwd.iterdir())):
        if dir.is_dir() and (dir / 'compile_commands.json').is_file():
            return dir / 'compile_commands.json'
    return find_upwards('compile_commands.json', start_dir=cwd)


def read_compile_db(path: Path) -> list[dict]:
    try:
        entries = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as err:
        raise FatalError(rf"could not read {bright(path)}: {err}") from err
    if not isinstance(entries, list):
        raise FatalError(rf"expected array at root of {bright(path.name)}; saw {type(entries).__name__}")
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise FatalError(rf"expected source [{i}] as JSON object; saw {type(entry).__name__}")
        if entry.get('file') is None:
            raise FatalError(rf"expected source [{i}] to have key {bright('file')}")
    return list({json.dumps(entry, sort_keys=True): entry for entry in entries}.values())


def join_arguments(arguments: list[str]) -> str:
    if utils.IS_WINDOWS:
        return subprocess.list2cmdline(arguments)

    # shlex.join() uses single quotes, and the patterns above match double quotes
    def quote(argument: str) -> str:
        if argument and not re.search(r'[\s"\'\\]', argument):
            return argument
        escaped = re.sub(r'(["\\])', r'\\\1', argument)
        return f'"{escaped}"'

    return ' '.join(quote(argument) for argument in arguments)


def unquote(text: str) -> str:
    return text[1:-1] if len(text) > 1 and text[0] == text[-1] == '"' else text


def sanitise_compile_command(command: str, pch: bool = False) -> tuple[str, Optional[Path]]:
    command = str(command).strip()
    dropped_pch = None
    # massage CMake PCH into behaving
    include_pch = CMAKE_PCH_INCLUDE.search(command)
    if include_pch:
        pch_path = Path(unquote(include_pch[1]))
        if not pch or not pch_path.is_file():
            dropped_pch = pch_path
            command = command[: include_pch.start()] + command[include_pch.end() :]
    # remove warning flags and other args that muck things up (e.g. GCC flags clang doesn't understand)
    return UNWANTED_ARGS.sub('', command).strip(), dropped_pch


def usable_entries(entries: list[dict], external: bool = False, pch: bool = False) -> tuple[list[dict], set[Path]]:
    """Returns the entries clang-tidy can check, sorted by file, and the precompiled headers dropped from them."""
    usable = []
    dropped_pchs = set()
    for entry in entries:
        file = Path(entry.get('directory') or '', entry['file']).resolve()
        if not external and EXTERNAL_SOURCE.search(str(file)):
            continue
        if not pch and CMAKE_PCH_SOURCE.search(str(file)):
            continue
        if not file.is_file():
            warning(f"source '{file}' did not exist or was not a file; ignoring")
            continue
        # clang-tidy also uses arguments if an entry has both
        entry = dict(entry)
        arguments = entry.pop('arguments', None)
        command = join_arguments(arguments) if arguments and isinstance(arguments, list) else entry.get('command')
        if command is None:
            raise FatalError(rf"expected source '{file}' to have key {bright('command')} or {bright('arguments')}")
        command, dropped_pch = sanitise_compile_command(command, pch)
        if dropped_pch is not None:
            dropped_pchs.add(dropped_pch)
        usable.append({**entry, 'command': command, 'file': str(file)})
    return sorted(usable, key=lambda entry: entry['file']), dropped_pchs


def entries_for(entries: list[dict], sources: list[Path]) -> list[dict]:
    files = {str(source) for source in sources}
    return [entry for entry in entries if entry['file'] in files]


def compile_patterns(patterns: Optional[list[str]]) -> list[re.Pattern]:
    compiled = []
    for pattern in patterns or ():
        try:
            compiled.append(re.compile(pattern))
        except re.error as err:
            raise FatalError(rf"{bright(pattern)} is not a valid regular expression: {err}") from err
    return compiled


def filter_sources(
    sources: list[Path], include: Optional[list[str]] = None, exclude: Optional[list[str]] = None
) -> list[Path]:
    include_patterns = compile_patterns(include)
    exclude_patterns = compile_patterns(exclude)
    return [
        s
        for s in sources
        if (not include_patterns or any(p.search(str(s)) for p in include_patterns))
        and not any(p.search(str(s)) for p in exclude_patterns)
    ]


# cmake starts its pch header with a system_header pragma, which hides every header the pch reaches from clang-tidy
def unhide_cmake_pch_headers(compile_db: list[dict], scratch: Path):
    copies: dict[Path, Optional[Path]] = {}

    def copy_without_pragma(header: Path) -> Optional[Path]:
        try:
            text = header.read_bytes()
        except OSError:
            return None
        unhidden = SYSTEM_HEADER_PRAGMA.sub(b'', text)
        if unhidden == text:
            return None
        copy = scratch / 'pch' / str(len(copies)) / header.name
        copy.parent.mkdir(parents=True)
        copy.write_bytes(unhidden)
        return copy

    def include_copy(include: re.Match, directory: Path) -> str:
        header = directory / unquote(include[2])
        if header not in copies:
            copies[header] = copy_without_pragma(header)
        copy = copies[header]
        if copy is None:
            return include[0]
        path = copy.as_posix()
        return include[1] + (f'"{path}"' if re.search(r'\s', path) else path)

    for entry in compile_db:
        command = entry['command']
        # a binary pch has already made the headers it holds system headers
        if CMAKE_PCH_INCLUDE.search(command):
            continue
        directory = Path(entry.get('directory') or '.')
        entry['command'] = CMAKE_PCH_HEADER_INCLUDE.sub(lambda include: include_copy(include, directory), command)
