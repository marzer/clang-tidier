#!/usr/bin/env python3
# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import argparse
import concurrent.futures as futures
import contextlib
import json
import multiprocessing
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from typing import Optional

import colorama
import misk

from . import paths
from .colour import *
from .version import *

NEWLINE = "\n"
IS_WINDOWS = platform.system() == r'Windows' or os.name == r'nt'
IS_WORKER = False
STOP = None
FATAL_ERROR = None
SESSION_FILE_LOCK = None
OUTPUT_LOCK = None
PROBLEMATIC_FILE_COUNT = None
ANSI_ESCAPE_CODES = re.compile(r'(?:\x1B[@-_]|[\x80-\x9F])[0-?]*[ -/]*[@-~]')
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
UNWANTED_ARGS = (
    r'-Wl,[a-zA-Z0-9_+=-]+',
    r'-fsanitize(=[a-zA-Z0-9_+-]+)?',
    r'-f(no-)?(time-trace|pch-(instantiate-templates|debuginfo|codegen|preprocess|validate-input-files-content))[a-zA-Z0-9_+=-]*',
    r'-static-asan[a-zA-Z0-9_+=-]*',
    r'-g(gdb[0-9]?|btf|dwarf)[a-zA-Z0-9_+=-]*',
    r'-s',
    r'-W(no-)?(error=)?[a-z][a-zA-Z0-9_+-]*',
)


def error(text):
    print(rf"{bright(rf'error:', 'red')} {text}", file=sys.stderr)


def sigint_handler(signal, frame):
    if STOP is not None:
        STOP.set()
    if not IS_WORKER:  # main thread
        print('\nKeyboardInterrupt caught; aborting...', flush=True)
    else:
        sys.exit(0)


@contextlib.contextmanager
def sigint_blocked():
    if not hasattr(signal, 'pthread_sigmask'):
        yield
        return
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})


def initialize_worker(stop, fatal_error, problematic_file_count, session_file_lock, output_lock):
    global IS_WORKER
    global STOP
    global FATAL_ERROR
    global PROBLEMATIC_FILE_COUNT
    global SESSION_FILE_LOCK
    global OUTPUT_LOCK
    IS_WORKER = True
    STOP = stop
    FATAL_ERROR = fatal_error
    PROBLEMATIC_FILE_COUNT = problematic_file_count
    SESSION_FILE_LOCK = session_file_lock
    OUTPUT_LOCK = output_lock
    colorama.init()
    signal.signal(signal.SIGINT, sigint_handler)
    if hasattr(signal, 'pthread_sigmask'):
        with contextlib.suppress(SystemExit):
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})


def worker_count(threads: Optional[int], jobs: int) -> int:
    count = min(os.cpu_count() or 1, jobs)
    if threads is not None:
        count = min(count, threads)
    if IS_WINDOWS:
        count = min(count, 61)
    return max(count, 1)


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


def find_apply_replacements(version: tuple[int, int, int]) -> Optional[str]:
    for name in (rf'clang-apply-replacements-{version[0]}', 'clang-apply-replacements'):
        if shutil.which(name):
            return name
    return None


def parse_batch(text: Optional[str]) -> tuple[int, int]:
    text = text.strip() if text is not None else ''
    if not text:
        return (1, 1)
    m = re.fullmatch(r'\s*([+-]?[0-9]+)[/\\: \t.,-]+?([+-]?[0-9]+)\s*', text)
    if not m:
        raise ValueError(rf"could not parse batch information from '{bright(text)}'")
    batch = (int(m[1]), int(m[2]))
    if batch[0] <= 0 or batch[1] <= 0:
        raise ValueError(r"values must be positive integers")
    if batch[0] > batch[1]:
        raise ValueError(r"index must not be greater than count")
    return batch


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
    command += ' '
    for arg in UNWANTED_ARGS:
        command = re.sub(rf'\s+{arg}\b', ' ', command)
    return command.strip(), dropped_pch


@contextlib.contextmanager
def scratch_directory() -> Iterator[Path]:
    paths.TEMP.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='run_', dir=str(paths.TEMP)))
    try:
        yield directory
    finally:
        shutil.rmtree(str(directory), ignore_errors=True)


# cmake starts its pch header with a system_header pragma, which hides every header the pch reaches from clang-tidy
def unhide_cmake_pch_headers(compile_db: list, scratch: Path):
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


def filter_sources(
    sources: list[Path], include: Optional[list[str]] = None, exclude: Optional[list[str]] = None
) -> list[Path]:
    include_patterns = [re.compile(s) for s in include] if include else []
    exclude_patterns = [re.compile(s) for s in exclude] if exclude else []
    return [
        s
        for s in sources
        if (not include_patterns or any(p.search(str(s)) for p in include_patterns))
        and not any(p.search(str(s)) for p in exclude_patterns)
    ]


def split_plugin_paths(text: str) -> list[str]:
    parts = re.split(r'[;' + (r'' if IS_WINDOWS else r':') + r']+', str(text))
    parts = [p.strip() for p in parts]
    return [p for p in parts if p]


def find_upwards(name: str, files=True, directories=False, start_dir: Optional[Path] = None) -> Optional[Path]:
    assert name is not None
    start_dir = Path.cwd() if start_dir is None else start_dir
    prev = None
    while True:
        dir = start_dir.resolve() if prev is None else prev.parent
        if not dir or dir == prev:
            break
        candidate = dir / name
        if files and candidate.is_file():
            return candidate
        if directories and candidate.is_dir():
            return candidate
        prev = dir
    return None


def find_compile_db(cwd: Path) -> Optional[Path]:
    # look in cwd
    if (cwd / 'compile_commands.json').is_file():
        return cwd / 'compile_commands.json'
    # search one step downwards
    for dir in sorted(cwd.iterdir()):
        if dir.is_dir() and (dir / 'compile_commands.json').is_file():
            return dir / 'compile_commands.json'
    # search upwards
    return find_upwards('compile_commands.json', start_dir=cwd)


def normalize_path(p: Path, relative_to: Optional[Path] = None, relative=False) -> Path:
    p = misk.coerce_path(p).resolve()
    if not relative:
        return p
    relative_to = misk.coerce_path(Path.cwd() if relative_to is None else relative_to).resolve()
    try:
        return Path(os.path.relpath(str(p), str(relative_to)))
    except ValueError:
        return p


def record_file_completed(session_file: Path, source_file: Path):
    assert SESSION_FILE_LOCK is not None
    with SESSION_FILE_LOCK:
        key = str(source_file)
        session_file.touch()
        with open(str(session_file), encoding='utf-8', mode='r+') as f:
            text = f.read()
            session = json.loads(text) if text.strip() else dict()
            assert isinstance(session, dict)
            if 'sources' not in session:
                session['sources'] = dict()
            if key not in session['sources']:
                session['sources'][key] = dict()
            session['sources'][key]['completed'] = True
            f.seek(0)
            json.dump(session, f, indent="\t")
            f.truncate()


def format_problems(
    src_file: Path,
    stdout: str,
    stderr: str,
    returncode: int = 0,
    labels_only: bool = False,
    werror: bool = False,
    relative_paths: bool = False,
) -> str:
    both_have_content = bool(stdout and stderr)
    indent = "    " if both_have_content else ""
    msg = ''
    for name, content in (('stdout', stdout), ('stderr', stderr)):
        if not content:
            continue
        if both_have_content:
            msg += f"\n  {name}:"
        for line in content.splitlines():
            if not line.strip():
                continue
            if labels_only and (re.match(r'^\s+', line) or re.match(r'^(.+?: )?note:', line)):
                continue
            msg += f"\n{indent}{line}"

    leading_newline = False
    if msg and labels_only:
        msg = re.sub(
            r'^.+?: warning: .+? \[([a-zA-Z0-9.,-]+)\]$',
            lambda m: "\n".join([rf'[{x}]' for x in m[1].split(',')]),
            msg,
            flags=re.MULTILINE,
        )
        msg = re.sub(r'^[ \t]+.*$', '', msg, flags=re.MULTILINE)
        msg = re.sub(r'\n\n+', '\n', msg)
        labels = [x.strip() for x in msg.split()]
        msg = "\n".join(sorted(misk.remove_duplicates([x for x in labels if x])))
    elif msg:
        msg = re.sub(
            r'^(.+?): warning: (.+?) (\[[a-zA-Z0-9.,-]+\])$',
            lambda m: rf'{m[1]}: {"error" if werror else "warning"}: {m[2]} {bright(m[3])}',
            msg,
            flags=re.MULTILINE,
        )
        msg = msg.replace(': error:', r': ' + bright('error:', colour='RED'))
        msg = msg.replace(': warning:', r': ' + bright('warning:', colour='YELLOW'))
        msg = msg.replace(': note:', r': ' + bright('note:', colour='CYAN'))
        msg = msg.replace(str(src_file), bright(normalize_path(src_file, relative=relative_paths)))
        msg = f'Problems found in {bright(normalize_path(src_file, relative=relative_paths))}:{msg}'
        leading_newline = True
    if returncode != 0:
        msg += f"\nclang-tidy subprocess exited with code {returncode}."
    msg = msg.strip()
    if not msg:
        return ''
    return f'{NEWLINE if leading_newline else ""}{msg}'


# one print can be many writes, which interleave across workers
def report(text: str):
    assert OUTPUT_LOCK is not None
    with OUTPUT_LOCK:
        print(text, flush=True)


def worker(
    clang_tidy_exe: str,
    clang_tidy_version: tuple[int, int, int],
    compile_db: Path,
    werror: bool,
    src_file: Path,
    session_file: Optional[Path],
    labels_only: bool,
    relative_paths: bool,
    fix: bool,
    plugins: list,
    fixes: Optional[Path],
):
    assert STOP is not None
    assert FATAL_ERROR is not None
    assert PROBLEMATIC_FILE_COUNT is not None
    if STOP.is_set():
        return

    assert src_file is not None
    try:
        src_file = misk.coerce_path(src_file).resolve()

        header_filters = []
        if misreads_header_filters(clang_tidy_version):
            config = subprocess.run(
                [clang_tidy_exe, rf'-p={compile_db.parent}', '--dump-config', str(src_file)],
                cwd=str(Path.cwd()),
                encoding='utf-8',
                capture_output=True,
                check=False,
            )
            if config.returncode == 0:
                header_filters = header_filter_args(config.stdout)

        # clang-apply-replacements reads only .yaml, so a worker killed mid-export leaves nothing it reads
        exported = fixes.with_suffix('.part') if fixes is not None else None
        proc = subprocess.run(
            make_clang_tidy_command(
                clang_tidy_exe,
                clang_tidy_version,
                compile_db,
                src_file,
                fix and exported is None,
                [p[0] for p in plugins],
                exported,
                header_filters,
            ),
            cwd=str(Path.cwd()),
            encoding='utf-8',
            capture_output=True,
            check=False,
        )

        def find_error(s) -> bool:
            return bool(re.search(rf'\s?(?:[Ww]arning|[Ee]rror|WARNING|ERROR):\s?', s))

        stdout = clean_clang_tidy_output(proc.stdout)
        stderr = clean_clang_tidy_output(proc.stderr)
        stdout_has_error = find_error(stdout)
        stderr_has_error = find_error(stderr)

        fixes_pending = False
        if exported is not None and exported.exists():
            assert fixes is not None
            # --fix applies nothing to a translation unit that failed to compile
            if proc.returncode == 0:
                text = drop_note_fixes(exported.read_text(encoding='utf-8'))
                fixes.write_text(text, encoding='utf-8')
                fixes_pending = True
                if stdout_has_error and not stderr_has_error and every_diagnostic_has_a_fix(text):
                    stdout_has_error = False
            exported.unlink()
        elif fix and exported is None and proc.returncode == 0 and stdout_has_error and not stderr_has_error:
            m = re.fullmatch(r'clang-tidy\s+applied\s+([0-9]+)\s+of\s+([0-9]+)\s+(suggested\s+)?fixes[.]?', stderr)
            if m and m[1] == m[2]:
                stdout_has_error = False

        found_error = stdout_has_error or stderr_has_error
        if proc.returncode == 0 and not found_error:
            if session_file and not fixes_pending:
                record_file_completed(session_file, src_file)
            if not labels_only:
                report(f'No problems found in {bright(normalize_path(src_file, relative=relative_paths))}.')
            return

        if proc.returncode != 0:
            FATAL_ERROR.set()
        if found_error:
            with PROBLEMATIC_FILE_COUNT.get_lock():
                PROBLEMATIC_FILE_COUNT.value += 1
        if werror:
            STOP.set()
        msg = format_problems(src_file, stdout, stderr, proc.returncode, labels_only, werror, relative_paths)
        if msg:
            report(msg)

    except Exception as exc:
        STOP.set()
        report(rf'[{type(exc).__name__}] {exc}')
        FATAL_ERROR.set()
        raise


def make_boolean_optional_arg(parser: argparse.ArgumentParser, name: str, default, help='', **kwargs):
    name = name.strip().lstrip('-')
    action = parser.add_argument(rf'--{name}', default=default, action=argparse.BooleanOptionalAction, **kwargs)
    action.help = help


def main_impl(exit_stack: contextlib.ExitStack):
    parser = argparse.ArgumentParser(
        description=r'clang-tidy runner for C and C++ projects.',
        epilog=rf'v{VERSION_STRING} - github.com/marzer/clang-tidier',
    )
    parser.add_argument(r'--version', action=r'store_true', help=r"print the version and exit", dest=r'print_version')
    parser.add_argument(
        r"compile_db_path",
        type=Path,
        nargs=r'?',
        default=None,
        help="path to compile_commands.json, or a directory containing it (default: discover automatically)",
    )
    parser.add_argument(
        r"--include", type=str, nargs='+', metavar=r"<regex>", help=rf"regular expression to select source files."
    )
    parser.add_argument(
        r"--exclude", type=str, nargs='+', metavar=r"<regex>", help=rf"regular expression to exclude source files."
    )
    parser.add_argument(r'--werror', action=r'store_true', help=r'stop on the first file that emits warnings')
    parser.add_argument(r"--threads", type=int, metavar=r"<num>", default=None, help=rf"number of threads to use.")
    parser.add_argument(r"--batch", type=str, metavar=r"num/denom", default="1/1", help=rf"batch subdivisions.")
    make_boolean_optional_arg(
        parser,
        r'session',
        default=True,
        help=r'saves run information so subsequent re-runs may avoid re-scanning files.',
    )
    make_boolean_optional_arg(
        parser, r'relative-paths', default=False, help=r'show paths as relative to CWD where possible.'
    )
    make_boolean_optional_arg(
        parser, r'external', default=False, help=r'include sources from external/system locations.'
    )
    make_boolean_optional_arg(parser, r'gitignore', default=True, help=r'skip sources that git ignores.')
    make_boolean_optional_arg(
        parser, r'pch', default=False, help=r'include build-system-generated precompiled header sources.'
    )
    make_boolean_optional_arg(parser, r'fix', default=False, help=r'attempt to apply clang-tidy fixes where possible.')
    parser.add_argument(r"--plugins", type=str, nargs='+', metavar=r"<path...>", help=rf"one or more plugins to load.")
    parser.add_argument(r"--plugin", type=str, nargs='+', help=argparse.SUPPRESS)
    parser.add_argument(r"--load", type=str, nargs='+', help=argparse.SUPPRESS)
    parser.add_argument(r'--where', action=r'store_true', help=argparse.SUPPRESS)
    parser.add_argument(r'--labels-only', action=r'store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.print_version:
        print(VERSION_STRING)
        return

    if args.where:
        print(paths.PACKAGE)
        return

    if not args.labels_only:
        print(rf'{bright("clang-tidier", colour="cyan")} v{VERSION_STRING} - github.com/marzer/clang-tidier')
    global STOP
    context = multiprocessing.get_context('spawn')
    STOP = context.Event()

    # parse batch number
    try:
        batch = parse_batch(args.batch)
    except ValueError as err:
        return rf"batch: {err}"

    # find compile_commands.json
    if args.compile_db_path is None:
        args.compile_db_path = find_compile_db(Path.cwd())
        if args.compile_db_path is None:
            return rf"could not find {bright('compile_commands.json')}"
        if not args.labels_only:
            print(
                rf"Found compilation database {bright(normalize_path(args.compile_db_path, relative=args.relative_paths))}"
            )
    else:
        if args.compile_db_path.exists() and args.compile_db_path.is_dir():
            args.compile_db_path /= 'compile_commands.json'
        if not args.compile_db_path.is_file():
            return rf"compilation database {bright(args.compile_db_path)} did not exist or was not a file"

    # read compilation db
    compile_db = json.loads(args.compile_db_path.read_text(encoding='utf-8'))
    if not isinstance(compile_db, list):
        return rf"expected array at root of {bright(args.compile_db_path.name)}; saw {type(compile_db).__name__}"
    if not compile_db:
        print("no work to do.")
        return 0
    compile_db = misk.remove_duplicates(compile_db)
    if STOP.is_set():
        return 0

    # enumerate translation units
    sources = []
    invalid_pchs = set()
    for i in range(len(compile_db)):
        source = compile_db[i]
        if not isinstance(source, dict):
            return rf"expected source [{i}] as JSON object; saw {type(source).__name__}"
        # sanity-check file path
        file = source.get('file', None)
        if file is None:
            return rf"expected source [{i}] to have key {bright('file')}"
        file = Path(file)
        if not file.is_absolute():
            directory = source.get('directory', None)
            if directory is not None:
                directory = Path(directory)
            if directory:
                file = directory / file
        file = file.resolve()
        # filter out various problematic/undesired things
        excluded = False
        if not excluded and not args.external:
            for exclude_pattern in (
                r'^/tmp/',
                r'^/var/tmp/',
                r'.*[/\\]_deps[/\\].*',
                r'/fsw-cmake/embedded_files/[a-zA-Z0-9_]+[.][ch](pp|xx|c|h)?$',
            ):
                if re.search(exclude_pattern, str(file)):
                    excluded = True
                    break
        if not excluded and not args.pch and CMAKE_PCH_SOURCE.search(str(file)):
            excluded = True
        if excluded:
            continue
        # check if the file exists
        if not (file.exists() and file.is_file()):
            print(rf"{bright(rf'warning:', 'yellow')} source '{file}' did not exist or was not a file; ignoring")
            continue
        # sanity-check command
        command = source.get('command', None)
        if command is None:
            return rf"expected source '{file}' to have key {bright('command')}"
        command, dropped_pch = sanitise_compile_command(command, args.pch)
        if dropped_pch is not None:
            invalid_pchs.add(dropped_pch)
        # commit back to db
        source['command'] = command
        source['file'] = str(file)
        sources.append(file)
    compile_db.sort(key=lambda x: x["file"])
    sources = misk.remove_duplicates(sorted([s for s in sources if s is not None]))

    # apply batching
    sources = sources[batch[0] - 1 :: batch[1]]

    if not sources:
        print("no work to do.")
        return 0

    # at this point sources[] contains the absolute paths of all the non-temp, non-_deps source files that actually
    # existed, with the file paths of compile_db being synchronized to match.
    #
    # we now prune compile_db of any entries that did not survive this first pass,
    # and generate the compile db hash based on that version of it
    #
    # (note: this is done before applying the user's filters; this is intentional)
    def prune_compile_db_to_match_sources():
        nonlocal compile_db
        nonlocal sources
        compile_db = [x for x in compile_db if Path(x["file"]) in sources]

    prune_compile_db_to_match_sources()
    compile_db_hash = misk.sha1(json.dumps(compile_db, indent="\t"))

    # apply include and exclude filters
    sources = filter_sources(sources, args.include, args.exclude)
    if not sources:
        print("no work to do.")
        return 0
    if STOP.is_set():
        return 0

    # detect clang-tidy
    clang_tidy_exe = 'clang-tidy'
    clang_tidy_label = clang_tidy_exe
    clang_tidy_version = (0, 0, 0)
    if not shutil.which('clang-tidy'):
        clang_tidy_exe = None
        for i in range(50, 6, -1):
            if shutil.which(rf'clang-tidy-{i}'):
                clang_tidy_exe = rf'clang-tidy-{i}'
                clang_tidy_label = clang_tidy_exe
                clang_tidy_version = (i, 0, 0)
                break
    if clang_tidy_exe is None:
        return rf"could not detect {bright('clang-tidy')}"
    if STOP.is_set():
        return 0

    # query the actual version
    try:
        detected_version = parse_clang_tidy_version(
            subprocess.run(
                [clang_tidy_exe, '--version'], cwd=str(Path.cwd()), encoding='utf-8', capture_output=True
            ).stdout
        )
        if detected_version is not None:
            clang_tidy_version = detected_version
            if not args.labels_only:
                print(
                    rf"Detected {bright(rf'clang-tidy v{clang_tidy_version[0]}.{clang_tidy_version[1]}.{clang_tidy_version[2]}')}"
                )
            clang_tidy_label = rf'clang-tidy-{clang_tidy_version[0]}'
    except Exception:
        pass  # a failure here doesn't really matter, it's just for finer-grained version checking
    if STOP.is_set():
        return 0

    # workers that each fix a header they share write over one another
    apply_replacements_exe = find_apply_replacements(clang_tidy_version) if args.fix else None

    # plugins:
    plugins = []
    if True:
        # helper for sanity-checking plugins
        def process_plugins(plugins_in: list[str], from_env=False):
            plugins = [str(p).strip() for p in plugins_in]
            plugins = [p for p in plugins if p]
            plugins = misk.remove_duplicates(sorted(plugins))

            # sanity-check and resolve symlinks
            for i in range(len(plugins)):
                elem = plugins[i]
                path = Path(os.path.abspath(elem))  # normalize without resolving
                target_path = path.resolve()
                if not target_path.is_file():
                    err = rf"plugin {bright(elem)} "
                    if from_env:
                        err += "(from env) "
                    if target_path != path:
                        err += rf"was symbolic link to {bright(target_path)} which "
                    err += rf"did not exist or was not a file"
                    if from_env:
                        print(rf"{bright(rf'warning:', 'yellow')} {err}; it will be ignored")
                        plugins[i] = None
                        continue
                    else:
                        return err
                plugins[i] = target_path

            plugins = [p for p in plugins if p]
            plugins = misk.remove_duplicates(sorted(plugins))

            plugins_in.clear()
            plugins_in += plugins
            return True

        # enumerate plugins from command-line
        plugins = (
            [p for p in (args.plugins if args.plugins else [])]
            + [p for p in (args.plugin if args.plugin else [])]
            + [p for p in (args.load if args.load else [])]
        )
        plugins_ok = process_plugins(plugins)
        if isinstance(plugins_ok, str):
            return plugins_ok

        # enumerate plugins from env
        env_plugins = []
        for key in ('CLANG_TIDY_PLUGINS', 'CLANG_TIDIER_PLUGINS'):
            env_plugins += split_plugin_paths(os.getenv(key, ''))
        process_plugins(env_plugins, True)
        env_plugins = [p for p in env_plugins if p not in plugins]

        if (plugins or env_plugins) and not args.labels_only:
            print(rf"Plugins:")
            if plugins:
                print("  " + "\n  ".join([rf"{p}" for p in plugins]))
            if env_plugins:
                print("  " + "\n  ".join([rf"{p} (from env)" for p in env_plugins]))

        # merge both, listify and get the last changed date/time for session purposes
        plugins = plugins + env_plugins
        plugins = misk.remove_duplicates(sorted(plugins))
        plugins = [[str(p), p.stat().st_mtime_ns] for p in plugins]

    # detect git + filter out gitignored files
    if (
        args.gitignore
        and find_upwards(".git", files=True, directories=True, start_dir=args.compile_db_path.parent) is not None
    ):
        if shutil.which('git') is not None:
            ignored_sources = set()
            ignored_dirs = set()
            ok_dirs = set()
            for source in sources:
                # check if it's in a known ignored directory first (cheaper)
                dir = source.parent
                in_ignored_dir = dir in ignored_dirs
                if not in_ignored_dir and dir not in ok_dirs:
                    if (
                        subprocess.run(
                            ['git', 'check-ignore', '--quiet', str(dir)],
                            capture_output=True,
                            encoding='utf-8',
                            cwd=str(dir),
                            check=False,
                        ).returncode
                        == 0
                    ):
                        ignored_dirs.add(dir)
                        in_ignored_dir = True
                    else:
                        ok_dirs.add(dir)
                # now check file
                if in_ignored_dir or (
                    subprocess.run(
                        ['git', 'check-ignore', '--quiet', str(source)],
                        capture_output=True,
                        encoding='utf-8',
                        cwd=str(dir),
                        check=False,
                    ).returncode
                    == 0
                ):
                    ignored_sources.add(source)
            sources = [s for s in sources if s not in ignored_sources]
            if not sources:
                print("no work to do.")
                return 0
        else:
            print(
                rf"{bright(rf'warning:', 'yellow')} detected a git repository but could not detect {bright('git')}; .gitignore rules will not be respected"
            )
    if STOP.is_set():
        return 0

    # prune compile db and write temp copy
    prune_compile_db_to_match_sources()
    scratch = exit_stack.enter_context(scratch_directory())
    unhide_cmake_pch_headers(compile_db, scratch)
    compile_db_tmp_path = scratch / 'compile_commands.json'
    with open(compile_db_tmp_path, encoding='utf-8', mode='w') as f:
        json.dump(compile_db, f, indent="\t")

    if invalid_pchs and args.pch:
        print(
            rf"{bright(rf'warning:', 'yellow')} detected precompiled headers with missing compilands; analysis will work but may be incomplete (run the regular build at least once to avoid this)"
        )

    # session
    session_id = misk.sha1(str(args.compile_db_path.resolve()))
    session_file = paths.TEMP / rf'session_{session_id}.json'
    session = None
    if args.session:
        session_file.parent.mkdir(exist_ok=True)
        write_session = False
        session_existed = False
        if session_file.exists():
            session_existed = True
            try:
                with open(session_file, encoding='utf-8') as f:
                    session = json.load(f)
            except Exception:
                print(rf"{bright(rf'warning:', 'yellow')} session could not be resumed: could not read session file")
                try:
                    session_file.unlink()
                except OSError:
                    pass
        if session is None:
            session = dict()
            write_session = True

        session_was_reset = False
        session_reset_reason = ''

        def reset_session(reason: str):
            nonlocal session_was_reset
            nonlocal session_reset_reason
            nonlocal write_session
            if session_was_reset:
                return
            session['sources'] = dict()
            write_session = True
            session_was_reset = True
            session_reset_reason = str(reason).strip()

        if 'id' not in session or session['id'] != session_id:
            session['id'] = session_id
            reset_session('session ID mismatched')

        if 'location' not in session or session['location'] != str(args.compile_db_path.resolve()):
            session['location'] = str(args.compile_db_path.resolve())
            reset_session('compilation database changed')

        if 'hash' not in session or session['hash'] != compile_db_hash:
            session['hash'] = compile_db_hash
            reset_session('compilation database changed')

        if 'clang_tidier_version' not in session or tuple(session['clang_tidier_version']) != VERSION:
            session['clang_tidier_version'] = VERSION
            reset_session('clang-tidier version changed')

        if 'clang_tidy_version' not in session or tuple(session['clang_tidy_version']) != clang_tidy_version:
            session['clang_tidy_version'] = clang_tidy_version
            reset_session('clang-tidy version changed')

        if 'sources' not in session:
            reset_session('no previously discovered sources')

        if 'plugins' not in session or session['plugins'] != plugins:
            session['plugins'] = plugins
            reset_session('plugins changed')

        # .clang-tidy configs
        config_search_dirs = set()
        for source in sources:
            config_search_dirs.add(source.parent)
        config_modified = set()
        for dir in config_search_dirs:
            cfg = find_upwards(".clang-tidy", files=True, directories=False, start_dir=dir)
            if cfg is not None:
                config_modified.add(cfg)
        config_modified = sorted([x.stat().st_mtime_ns for x in config_modified])
        config_modified = config_modified[-1] if config_modified else 0
        if 'config_modified' not in session or session['config_modified'] != config_modified:
            session['config_modified'] = config_modified
            reset_session('.clang-tidy config modified')

        # other misc build generator files
        build_scripts_modified = []
        for filename in ('build.ninja', 'CMakeCache.txt'):
            file = args.compile_db_path.parent / filename
            if file.exists():
                build_scripts_modified.append(file)
        build_scripts_modified = sorted([x.stat().st_mtime_ns for x in build_scripts_modified])
        build_scripts_modified = build_scripts_modified[-1] if build_scripts_modified else 0
        if 'build_scripts_modified' not in session or session['build_scripts_modified'] != build_scripts_modified:
            session['build_scripts_modified'] = build_scripts_modified
            reset_session('build scripts modified')

        # this script
        clang_tidier_modified = Path(__file__)
        clang_tidier_modified = clang_tidier_modified.stat().st_mtime_ns if clang_tidier_modified.exists() else 0
        if 'clang_tidier_modified' not in session or session['clang_tidier_modified'] != clang_tidier_modified:
            session['clang_tidier_modified'] = clang_tidier_modified
            reset_session('clang-tidier script modified')

        completed_sources = set()
        any_completed = False
        all_completed = True
        for source in sources:
            source_key = str(source.resolve())
            if source_key not in session['sources']:
                session['sources'][source_key] = dict()
                write_session = True
            source_obj = session['sources'][source_key]
            source_modified = source.stat().st_mtime_ns
            if 'modified' not in source_obj or source_obj['modified'] != source_modified:
                source_obj['modified'] = source_modified
                source_obj['completed'] = False
                write_session = True
            if 'completed' not in source_obj:
                source_obj['completed'] = False
                write_session = True
            if source_obj['completed']:
                completed_sources.add(source)
                any_completed = True
            else:
                all_completed = False
        if all_completed:
            for _, v in session['sources'].items():
                v['completed'] = False
            completed_sources.clear()
            write_session = True
        if write_session:
            with open(session_file, encoding='utf-8', mode='w') as f:
                json.dump(session, f, indent="\t")

        if not args.labels_only:
            if session_existed and (all_completed or session_was_reset):
                print(
                    rf'Restarting session {bright(session_id)}{rf" (restarted because {session_reset_reason})" if session_was_reset and session_reset_reason else ""}'
                )
            elif session_existed and any_completed:
                print(rf'Resuming session {bright(session_id)}')
            else:
                print(rf'Starting session {bright(session_id)}')

        sources = [s for s in sources if s not in completed_sources]
        if not sources:
            print("No work to do.")
            return 0
    if STOP.is_set():
        return 0

    # run clang-tidy on each file
    global FATAL_ERROR
    global PROBLEMATIC_FILE_COUNT
    global SESSION_FILE_LOCK
    global OUTPUT_LOCK
    FATAL_ERROR = context.Event()
    PROBLEMATIC_FILE_COUNT = context.Value('i', 0)
    SESSION_FILE_LOCK = context.Lock()
    OUTPUT_LOCK = context.Lock()
    if not args.labels_only:
        print(rf'Running {bright(clang_tidy_label)} on {len(sources)} file{"s" if len(sources) > 1 else ""}')
    fixes = scratch / 'fixes'
    fixes.mkdir()
    with futures.ProcessPoolExecutor(
        max_workers=worker_count(args.threads, len(sources)),
        mp_context=context,
        initializer=initialize_worker,
        initargs=(STOP, FATAL_ERROR, PROBLEMATIC_FILE_COUNT, SESSION_FILE_LOCK, OUTPUT_LOCK),
    ) as executor:
        with sigint_blocked():
            jobs = [
                executor.submit(
                    worker,
                    clang_tidy_exe,
                    clang_tidy_version,
                    compile_db_tmp_path,
                    args.werror,
                    f,
                    session_file if session is not None else None,
                    args.labels_only,
                    args.relative_paths,
                    args.fix,
                    plugins,
                    fixes / f'{i}.yaml' if apply_replacements_exe is not None else None,
                )
                for i, f in enumerate(sources)
            ]
        for future in futures.as_completed(jobs):
            if STOP.is_set():
                future.cancel()
                continue
            try:
                future.result()
            except Exception:
                STOP.set()
                executor.shutdown(wait=False, cancel_futures=True)
                FATAL_ERROR.set()
                raise

    if apply_replacements_exe is not None and any(fixes.glob('*.yaml')):
        proc = subprocess.run(
            [apply_replacements_exe, str(fixes)],
            cwd=str(Path.cwd()),
            encoding='utf-8',
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            output = clean_clang_tidy_output(f'{proc.stdout}\n{proc.stderr}')
            return rf"{bright(apply_replacements_exe)} could not apply the fixes{(':' + NEWLINE + output) if output else ''}"

    if FATAL_ERROR.is_set():
        return r'An error occurred.'

    with PROBLEMATIC_FILE_COUNT.get_lock():
        if PROBLEMATIC_FILE_COUNT.value:
            if not args.labels_only:
                count = int(PROBLEMATIC_FILE_COUNT.value)
                print(rf'{bright(clang_tidy_label)} found problems in {count} file{"" if count == 1 else "s"}.')
            return 1

    return 0


def main():
    signal.signal(signal.SIGINT, sigint_handler)
    colorama.init()
    result = None
    try:
        with contextlib.ExitStack() as exit_stack:
            result = main_impl(exit_stack)
        if result is None:
            sys.exit(0)
        elif isinstance(result, int):
            sys.exit(result)
        elif isinstance(result, str):  # error message
            error(result)
            sys.exit(-1)
        else:
            error('unexpected result type')
            sys.exit(-1)
    except SystemExit as exit:
        raise exit from None
    except argparse.ArgumentError as err:
        error(err)
        sys.exit(-1)
    except BaseException as err:
        with StringIO() as buf:
            buf.write(
                f'\n{dim("*************", "red")}\n\n'
                'You appear to have triggered an internal bug!'
                f'\n{style("Please file an issue at github.com/marzer/clang-tidier/issues")}'
                '\nMany thanks!'
                f'\n\n{dim("*************", "red")}\n\n'
            )
            misk.print_exception(err, include_type=True, include_traceback=True, skip_frames=1, logger=buf)
            buf.write(f'{dim("*************", "red")}\n')
            print(buf.getvalue(), file=sys.stderr)
        sys.exit(-1)


if __name__ == '__main__':
    main()
