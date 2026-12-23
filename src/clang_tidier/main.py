#!/usr/bin/env python3
# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import argparse
import json
import re
import sys
from io import StringIO, TextIOWrapper
from pathlib import Path
from typing import Callable, Optional

import colorama
import misk

from . import paths
from .checker import Checker, Report
from .clang_tidy import ClangTidy, find_clang_tidy
from .colour import bright, dim, style
from .compile_db import (
    entries_for,
    filter_sources,
    find_compile_db,
    read_compile_db,
    unhide_cmake_pch_headers,
    usable_entries,
)
from .fixes import apply_replacements, find_apply_replacements
from .git import without_ignored
from .plugins import plugins_from_command_line, plugins_from_environment
from .runner import Runner, worker_count
from .session import Session, make_fingerprint
from .utils import FatalError, error, normalize_path, scratch_directory, warning
from .version import VERSION_STRING

INTERRUPTED_EXIT_CODE = 130


def make_boolean_optional_arg(parser: argparse.ArgumentParser, name: str, default, help='', **kwargs):
    name = name.strip().lstrip('-')
    action = parser.add_argument(rf'--{name}', default=default, action=argparse.BooleanOptionalAction, **kwargs)
    action.help = help


def parse_args() -> argparse.Namespace:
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
    parser.add_argument(
        r"--plugins",
        type=str,
        nargs='+',
        action='extend',
        default=[],
        metavar=r"<path...>",
        help=rf"one or more plugins to load.",
    )
    for alias in (r"--plugin", r"--load"):
        parser.add_argument(alias, type=str, nargs='+', action='extend', dest='plugins', help=argparse.SUPPRESS)
    parser.add_argument(r'--where', action=r'store_true', help=argparse.SUPPRESS)
    parser.add_argument(r'--labels-only', action=r'store_true', help=argparse.SUPPRESS)
    return parser.parse_args()


def parse_batch(text: Optional[str]) -> tuple[int, int]:
    text = text.strip() if text is not None else ''
    if not text:
        return (1, 1)
    m = re.fullmatch(r'\s*([+-]?[0-9]+)[/\\: \t.,-]+?([+-]?[0-9]+)\s*', text)
    if not m:
        raise FatalError(rf"batch: could not parse batch information from '{bright(text)}'")
    batch = (int(m[1]), int(m[2]))
    if batch[0] <= 0 or batch[1] <= 0:
        raise FatalError(r"batch: values must be positive integers")
    if batch[0] > batch[1]:
        raise FatalError(r"batch: index must not be greater than count")
    return batch


def locate_compile_db(path: Optional[Path]) -> Path:
    if path is None:
        found = find_compile_db(Path.cwd())
        if found is None:
            raise FatalError(rf"could not find {bright('compile_commands.json')}")
        return found
    if path.is_dir():
        path /= 'compile_commands.json'
    if not path.is_file():
        raise FatalError(rf"compilation database {bright(path)} did not exist or was not a file")
    return path


def load_plugins(command_line: list[str], log: Callable) -> list[Path]:
    plugins = plugins_from_command_line(command_line)
    env_plugins = [p for p in plugins_from_environment() if p not in plugins]
    if plugins or env_plugins:
        log('\n  '.join(['Plugins:', *(str(p) for p in plugins), *(f'{p} (from env)' for p in env_plugins)]))
    return sorted(plugins + env_plugins)


def check_sources(
    args: argparse.Namespace,
    clang_tidy: ClangTidy,
    compile_db: Path,
    plugins: list[Path],
    sources: list[Path],
    session: Optional[Session],
    scratch: Path,
) -> list[Report]:
    threads = args.threads
    apply_replacements_exe = find_apply_replacements(clang_tidy.version) if args.fix else None
    if args.fix and apply_replacements_exe is None and len(sources) > 1:
        warning(rf"could not detect {bright('clang-apply-replacements')}; files will be fixed one at a time")
        threads = 1
    fixes = scratch / 'fixes'
    fixes.mkdir()

    runner = Runner()
    checker = Checker(
        runner,
        clang_tidy,
        compile_db,
        plugins,
        fix=args.fix,
        export_directory=fixes if apply_replacements_exe is not None else None,
        werror=args.werror,
        labels_only=args.labels_only,
        relative_paths=args.relative_paths,
    )
    reports: list[Report] = []

    def handle(report: Report):
        reports.append(report)
        if report.text:
            print(report.text, flush=True)
        if session is not None and report.passed:
            session.record_passed(report.source)

    try:
        runner.for_each(checker.check, sources, worker_count(threads, len(sources)), handle)
    finally:
        if session is not None:
            session.save()
    if apply_replacements_exe is not None and any(report.fixes_pending for report in reports):
        apply_replacements(apply_replacements_exe, fixes)
    return reports


def run(args: argparse.Namespace) -> int:
    log = (lambda *_: None) if args.labels_only else print
    log(rf'{bright("clang-tidier", colour="cyan")} v{VERSION_STRING} - github.com/marzer/clang-tidier')

    batch_index, batch_count = parse_batch(args.batch)
    compile_db_path = locate_compile_db(args.compile_db_path)
    if args.compile_db_path is None:
        log(rf"Found compilation database {bright(normalize_path(compile_db_path, relative=args.relative_paths))}")

    entries, dropped_pchs = usable_entries(read_compile_db(compile_db_path), args.external, args.pch)
    sources = sorted({Path(entry['file']) for entry in entries})[batch_index - 1 :: batch_count]
    # hashed before --include and --exclude apply, so that changing them does not restart the session
    compile_db_hash = misk.sha1(json.dumps(entries_for(entries, sources), indent="\t"))
    sources = filter_sources(sources, args.include, args.exclude)
    if args.gitignore:
        sources = without_ignored(sources)
    if not sources:
        print("no work to do.")
        return 0

    clang_tidy = find_clang_tidy()
    if clang_tidy.version[0]:
        log(rf"Detected {bright('clang-tidy v' + '.'.join(str(v) for v in clang_tidy.version))}")
    plugins = load_plugins(args.plugins, log)
    if dropped_pchs and args.pch:
        warning(
            "detected precompiled headers with missing compilands; analysis will work but may be incomplete "
            "(run the regular build at least once to avoid this)"
        )

    with scratch_directory() as scratch:
        entries = entries_for(entries, sources)
        unhide_cmake_pch_headers(entries, scratch)
        sanitised_compile_db = scratch / 'compile_commands.json'
        sanitised_compile_db.write_text(json.dumps(entries, indent="\t"), encoding='utf-8')

        session = None
        if args.session:
            fingerprint = make_fingerprint(compile_db_path, compile_db_hash, clang_tidy.version, plugins, sources)
            session = Session(compile_db_path, fingerprint, sources, scratch)
            sources = session.remaining
            log(session.description)

        log(rf'Running {bright(clang_tidy.label)} on {len(sources)} file{"s" if len(sources) > 1 else ""}')
        reports = check_sources(args, clang_tidy, sanitised_compile_db, plugins, sources, session, scratch)

    if any(report.clang_tidy_failed for report in reports):
        raise FatalError('An error occurred.')
    count = sum(report.has_problems for report in reports)
    if count:
        log(rf'{bright(clang_tidy.label)} found problems in {count} file{"" if count == 1 else "s"}.')
        return 1
    return 0


def print_bug_report(err: Exception):
    stars = dim("*************", "red")
    with StringIO() as buf:
        buf.write(
            f'\n{stars}\n\n'
            'You appear to have triggered an internal bug!'
            f'\n{style("Please file an issue at github.com/marzer/clang-tidier/issues")}'
            '\nMany thanks!'
            f'\n\n{stars}\n\n'
        )
        misk.print_exception(err, include_type=True, include_traceback=True, skip_frames=1, logger=buf)
        buf.write(f'{stars}\n')
        print(buf.getvalue(), file=sys.stderr)


def main():
    # on windows, the encoding of piped output lacks most characters
    if isinstance(sys.stdout, TextIOWrapper):
        sys.stdout.reconfigure(errors='replace')
    colorama.init()
    try:
        args = parse_args()
        if args.print_version:
            print(VERSION_STRING)
        elif args.where:
            print(paths.PACKAGE)
        else:
            sys.exit(run(args))
    except FatalError as err:
        error(err)
        sys.exit(-1)
    except KeyboardInterrupt:
        print('\nInterrupted.', flush=True)
        sys.exit(INTERRUPTED_EXIT_CODE)
    except Exception as err:
        print_bug_report(err)
        sys.exit(-1)


if __name__ == '__main__':
    main()
