# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import importlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from clang_tidier import paths, utils
from clang_tidier.checker import format_problems
from clang_tidier.clang_tidy import (
    clean_clang_tidy_output,
    header_filter_args,
    make_clang_tidy_command,
    misreads_header_filters,
    parse_clang_tidy_version,
)
from clang_tidier.colour import bright
from clang_tidier.compile_db import (
    filter_sources,
    find_compile_db,
    join_arguments,
    read_compile_db,
    sanitise_compile_command,
    unhide_cmake_pch_headers,
    usable_entries,
)
from clang_tidier.fixes import applied_every_fix, drop_note_fixes, every_diagnostic_has_a_fix, has_truncated_fix
from clang_tidier.git import without_ignored
from clang_tidier.plugins import plugins_from_command_line, plugins_from_environment, split_plugin_paths
from clang_tidier.runner import Runner, worker_count
from clang_tidier.session import SAVE_INTERVAL, Session
from clang_tidier.utils import FatalError, find_upwards, normalize_path, scratch_directory
from clang_tidier.version import VERSION, VERSION_STRING

# the package exports a function that is also called main
parse_batch = importlib.import_module('clang_tidier.main').parse_batch


def test_version_is_three_part_tuple_matching_string():
    assert isinstance(VERSION, tuple)
    assert len(VERSION) == 3
    assert all(isinstance(v, int) for v in VERSION)
    assert VERSION_STRING == '.'.join(str(v) for v in VERSION)


def test_version_file_on_disk_is_a_clean_triplet():
    raw = (Path(__file__).parents[1] / r'VERSION').read_text(encoding='utf-8')
    stripped = raw.strip()
    assert '\n' not in stripped
    parts = stripped.split('.')
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)
    assert stripped == VERSION_STRING


def test_clean_clang_tidy_output_of_nothing_is_empty():
    assert clean_clang_tidy_output(None) == ''
    assert clean_clang_tidy_output('  \r\n ') == ''


def test_clean_clang_tidy_output_strips_colour_line_endings_and_summaries():
    raw = (
        '\x1b[1ma.cpp:1:1: \x1b[0;35mwarning: \x1b[0mthing [check-a]\r\n'
        '3 warnings generated.\r\n'
        '2 errors and 1 warning generated.\r\n'
        'Error while processing /src/a.cpp.\r\n'
    )
    assert clean_clang_tidy_output(raw) == 'a.cpp:1:1: warning: thing [check-a]'


@pytest.mark.parametrize(
    'output,expected',
    [
        ('Ubuntu LLVM version 22.1.8\n  Optimized build.\n', (22, 1, 8)),
        ('LLVM (http://llvm.org/):\n  LLVM version 14.0.0\n  Optimized build.\n', (14, 0, 0)),
        ('Ubuntu LLVM version 14.0.0-1ubuntu1.1\n', (14, 0, 0)),
        ('Homebrew LLVM version 18.1\n', (18, 1, 0)),
        ('no version here', None),
        ('', None),
    ],
)
def test_parse_clang_tidy_version(output, expected):
    assert parse_clang_tidy_version(output) == expected


@pytest.mark.parametrize(
    'version,use_colour,allow_no_checks',
    [((11, 0, 0), False, False), ((12, 0, 0), True, False), ((18, 1, 8), True, False), ((19, 1, 0), True, True)],
)
def test_clang_tidy_command_gates_flags_on_the_clang_tidy_version(version, use_colour, allow_no_checks):
    command = make_clang_tidy_command('clang-tidy', version, Path('/build/compile_commands.json'), Path('/src/a.cpp'))
    assert ('--use-color=false' in command) == use_colour
    assert ('--allow-no-checks' in command) == allow_no_checks


def test_clang_tidy_command_points_at_the_compile_db_and_ends_with_the_source():
    command = make_clang_tidy_command(
        'clang-tidy-18',
        (18, 1, 8),
        Path('/build/compile_commands.json'),
        Path('/src/a.cpp'),
        fix=True,
        plugins=['/p/one.so', '/p/two.so'],
    )
    assert command[0] == 'clang-tidy-18'
    assert command[1] == f'-p={Path("/build")}'
    assert '--quiet' in command
    assert '--warnings-as-errors=-*' in command
    assert '--fix' in command
    assert command[-3:] == ['--load=/p/one.so', '--load=/p/two.so', str(Path('/src/a.cpp'))]


def test_clang_tidy_command_exporting_fixes_applies_none():
    command = make_clang_tidy_command(
        'clang-tidy',
        (18, 1, 8),
        Path('/b/compile_commands.json'),
        Path('/s/a.cpp'),
        export_fixes=Path('/scratch/fixes/0.part'),
    )
    assert f'--export-fixes={Path("/scratch/fixes/0.part")}' in command
    assert '--fix' not in command


def test_clang_tidy_command_without_fix_or_plugins():
    command = make_clang_tidy_command('clang-tidy', (18, 1, 8), Path('/b/compile_commands.json'), Path('/s/a.cpp'))
    assert not [c for c in command if c.startswith(('--fix', '--export-fixes'))]
    assert not [c for c in command if c.startswith('--load=')]


@pytest.mark.parametrize(
    'version,misreads',
    [
        ((18, 1, 8), False),
        ((19, 1, 0), True),
        ((19, 1, 7), True),
        ((20, 1, 2), True),
        ((20, 1, 3), False),
        ((21, 1, 0), False),
    ],
)
def test_header_filters_are_misread_from_clang_tidy_19_to_20_1_2(version, misreads):
    assert misreads_header_filters(version) == misreads


@pytest.mark.parametrize(
    'header_filter,exclude_header_filter,expected',
    [
        ("'.*'", "''", ['--header-filter=.*', '--exclude-header-filter=']),
        ("'it''s/.*'", 'build/gen', ["--header-filter=it's/.*", '--exclude-header-filter=build/gen']),
        ('"/j\u00fcrgen/\\\\.h"', "''", ['--header-filter=/j\u00fcrgen/\\.h', '--exclude-header-filter=']),
        ('"\\e"', "'x'", ['--exclude-header-filter=x']),
    ],
    ids=['single_quoted', 'escaped_quote_and_plain', 'double_quoted', 'undecodable'],
)
def test_header_filter_args_reads_both_filters_from_a_dumped_config(header_filter, exclude_header_filter, expected):
    config = (
        '---\n'
        "Checks:          '-*,readability-braces-around-statements'\n"
        f'HeaderFilterRegex: {header_filter}\n'
        f'ExcludeHeaderFilterRegex: {exclude_header_filter}\n'
        'SystemHeaders:   false\n'
        '...\n'
    )
    assert header_filter_args(config) == expected


def test_header_filter_args_skips_a_filter_the_config_lacks():
    assert header_filter_args("---\nHeaderFilterRegex: '.*'\n...\n") == ['--header-filter=.*']
    assert header_filter_args('') == []


UNFIXABLE_DIAGNOSTIC = '''\
  - DiagnosticName:  clang-diagnostic-parentheses
    DiagnosticMessage:
      Message:         using the result of an assignment as a condition without parentheses
      FilePath:        '/src/a.cpp'
      FileOffset:      25
      Replacements:    []
    Notes:
      - Message:         place parentheses around the assignment to silence this warning
        FilePath:        '/src/a.cpp'
        FileOffset:      25
        Replacements:
          - FilePath:        '/src/a.cpp'
            Offset:          23
            Length:          0
            ReplacementText: '('
    Level:           Warning
    BuildDirectory:  '/build'
'''

FIXABLE_DIAGNOSTIC = '''\
  - DiagnosticName:  readability-braces-around-statements
    DiagnosticMessage:
      Message:         statement should be inside braces
      FilePath:        '/src/a.cpp'
      FileOffset:      29
      Replacements:
        - FilePath:        '/src/a.cpp'
          Offset:          29
          Length:          0
          ReplacementText: ' {'
    Level:           Warning
    BuildDirectory:  '/build'
'''


def exported_fixes(*diagnostics: str) -> str:
    return "---\nMainSourceFile:  '/src/a.cpp'\nDiagnostics:\n" + ''.join(diagnostics) + '...\n'


def test_note_fixes_are_dropped_and_the_rest_of_each_diagnostic_kept():
    kept = drop_note_fixes(exported_fixes(UNFIXABLE_DIAGNOSTIC, FIXABLE_DIAGNOSTIC))
    assert 'Notes:' not in kept
    assert "ReplacementText: '('" not in kept
    assert "ReplacementText: ' {'" in kept
    assert kept.count('    Level:           Warning\n    BuildDirectory:  ') == 2
    assert kept.endswith('...\n')


def test_a_file_counts_as_fixed_only_when_every_diagnostic_carries_its_own_fix():
    assert every_diagnostic_has_a_fix(drop_note_fixes(exported_fixes(FIXABLE_DIAGNOSTIC)))
    assert not every_diagnostic_has_a_fix(drop_note_fixes(exported_fixes(UNFIXABLE_DIAGNOSTIC, FIXABLE_DIAGNOSTIC)))


def test_a_replacement_cut_short_at_a_byte_that_is_not_utf_8_is_detected():
    truncated = FIXABLE_DIAGNOSTIC.replace("ReplacementText: ' {'", 'ReplacementText: "return v == \'\ufffd"')
    assert has_truncated_fix(exported_fixes(FIXABLE_DIAGNOSTIC, truncated))
    assert not has_truncated_fix(exported_fixes(FIXABLE_DIAGNOSTIC))
    assert not has_truncated_fix(exported_fixes(FIXABLE_DIAGNOSTIC.replace('statement', '\ufffd')))


@pytest.mark.parametrize(
    'output,expected',
    [
        ('clang-tidy applied 2 of 2 suggested fixes.', True),
        ('clang-tidy applied 1 of 2 suggested fixes.', False),
        ('', False),
    ],
)
def test_applied_every_fix_compares_both_counts(output, expected):
    assert applied_every_fix(output) == expected


SLEEP = [sys.executable, '-c', 'import time; time.sleep(30)']


def test_runner_handles_the_result_of_every_job_on_the_calling_thread():
    results = []
    threads = set()

    def handle(result):
        results.append(result)
        threads.add(threading.get_ident())

    Runner().for_each(lambda item: item * 2, range(100), 8, handle)
    assert sorted(results) == [i * 2 for i in range(100)]
    assert threads == {threading.get_ident()}


def test_runner_starts_no_more_jobs_after_stop():
    runner = Runner()
    results = []

    def job(item):
        if item == 2:
            runner.stop()
        return item

    runner.for_each(job, range(10), 1, results.append)
    assert results == [0, 1, 2]


def test_runner_raises_the_exception_of_a_job_and_ends_the_other_processes():
    runner = Runner()

    def job(command):
        if command is None:
            time.sleep(0.5)
            raise KeyError('job')
        return runner.run(command)

    start = time.monotonic()
    with pytest.raises(KeyError, match='job'):
        runner.for_each(job, [SLEEP, None, SLEEP, SLEEP], 2, lambda _: None)
    assert time.monotonic() - start < 20


def test_runner_ends_a_process_that_starts_after_terminate():
    runner = Runner()
    runner.terminate()
    start = time.monotonic()
    assert runner.run(SLEEP).returncode != 0
    assert time.monotonic() - start < 20


@pytest.mark.skipif(os.name == 'nt', reason='sends a posix signal')
def test_runner_is_interrupted_when_ctrl_c_ends_a_process():
    code = 'import os, signal; signal.signal(signal.SIGINT, signal.SIG_DFL); os.kill(os.getpid(), signal.SIGINT)'
    with pytest.raises(KeyboardInterrupt):
        Runner().run([sys.executable, '-c', code])


@pytest.mark.parametrize(
    'text,expected',
    [
        (None, (1, 1)),
        ('', (1, 1)),
        ('  ', (1, 1)),
        ('1/1', (1, 1)),
        (' 2 / 3 ', (2, 3)),
        ('2:3', (2, 3)),
        ('3\\4', (3, 4)),
        ('1,2', (1, 2)),
        ('1-2', (1, 2)),
        ('1 2', (1, 2)),
    ],
)
def test_parse_batch_accepts(text, expected):
    assert parse_batch(text) == expected


@pytest.mark.parametrize(
    'text,message',
    [
        ('x', 'could not parse'),
        ('1', 'could not parse'),
        ('1/2/3', 'could not parse'),
        ('0/1', 'positive integers'),
        ('1/0', 'positive integers'),
        ('-1/2', 'positive integers'),
        ('3/2', 'greater than count'),
    ],
)
def test_parse_batch_rejects(text, message):
    with pytest.raises(FatalError, match=message):
        parse_batch(text)


def test_sanitise_compile_command_strips_flags_clang_tidy_chokes_on():
    command, dropped_pch = sanitise_compile_command(
        ' g++ -I/inc -DFOO=1 -std=c++17 -Wall -Wextra -Werror=format -Wno-unused -fsanitize=address'
        ' -Wl,--as-needed -ftime-trace -fno-pch-codegen -static-asan -ggdb3 -s -o a.o -c a.cpp '
    )
    assert command.split() == ['g++', '-I/inc', '-DFOO=1', '-std=c++17', '-o', 'a.o', '-c', 'a.cpp']
    assert command == command.strip()
    assert dropped_pch is None


@pytest.mark.parametrize(
    'flag',
    [
        '-Wformat=2',
        '-Werror=format=2',
        '-Wno-error=frame-larger-than=1024',
        '-Wl,-rpath,/opt/lib',
        '-Wl,-rpath,"/opt/some lib"',
        '-Wp,-MD,a.d',
        '-Wp,-MMD,a.d',
        '-fsanitize=address,undefined',
        '-fsanitize-recover=all',
        '-ftime-trace=/tmp/trace.json',
        '-fpch-instantiate-templates',
        '-gdwarf-4',
    ],
)
def test_sanitise_compile_command_strips_all_of_a_flag(flag):
    command, _ = sanitise_compile_command(f'g++ {flag} -c a.cpp {flag}')
    assert command.split() == ['g++', '-c', 'a.cpp']


@pytest.mark.parametrize('flag', ['-Wp,-D_FORTIFY_SOURCE=3', '-Wa,--noexecstack', '-std=c++17', '-stdlib=libc++'])
def test_sanitise_compile_command_does_not_strip_flags_clang_tidy_accepts(flag):
    command, _ = sanitise_compile_command(f'g++ {flag} -c a.cpp')
    assert command.split() == ['g++', flag, '-c', 'a.cpp']


ARGUMENTS = ['c++', '-DTEXT="a b"', r'-DPATH=C:\dir', "-DCHAR='x'", '-I/some dir', '', '-c', 'a.cpp']


@pytest.mark.skipif(os.name == 'nt', reason='windows quotes arguments differently')
def test_join_arguments_quotes_arguments_for_a_posix_shell():
    assert shlex.split(join_arguments(ARGUMENTS)) == ARGUMENTS


def test_join_arguments_quotes_arguments_for_windows(monkeypatch):
    monkeypatch.setattr(utils, 'IS_WINDOWS', True)
    assert join_arguments(['cl.exe', r'/IC:\some dir', r'/IC:\dir']) == r'cl.exe "/IC:\some dir" /IC:\dir'


@pytest.fixture
def source(tmp_path) -> Path:
    path = (tmp_path / 'a.cpp').resolve()
    path.write_text('', encoding='utf-8')
    return path


@pytest.mark.parametrize('command', [{}, {'command': 'c++ -DUNUSED -c a.cpp'}], ids=['alone', 'with_a_command'])
def test_usable_entries_replaces_arguments_with_a_sanitised_command(source, command):
    entry = {'directory': str(source.parent), 'file': 'a.cpp', 'arguments': ['c++', '-Wall', '-c', 'a.cpp'], **command}
    [usable], _ = usable_entries([entry], external=True)
    assert usable.pop('command').split() == ['c++', '-c', 'a.cpp']
    assert usable == {'directory': str(source.parent), 'file': str(source)}


def test_usable_entries_drops_a_cmake_pch_from_arguments(source):
    pch = '/build dir/CMakeFiles/x.dir/cmake_pch.hxx.pch'
    arguments = ['clang++', '-Xclang', '-include-pch', '-Xclang', pch, '-c', 'a.cpp']
    [usable], dropped_pchs = usable_entries([{'file': str(source), 'arguments': arguments}], external=True)
    assert usable['command'].split() == ['clang++', '-c', 'a.cpp']
    assert dropped_pchs == {Path(pch)}


@pytest.mark.parametrize('entry', [{}, {'arguments': []}, {'arguments': 'c++ -c a.cpp'}])
def test_usable_entries_rejects_an_entry_without_a_command(source, entry):
    with pytest.raises(FatalError, match='to have key'):
        usable_entries([{'file': str(source), **entry}], external=True)


def test_sanitise_compile_command_drops_a_cmake_pch_by_default():
    pch = Path('/build/CMakeFiles/x.dir/cmake_pch.hxx.pch')
    command, dropped_pch = sanitise_compile_command(f'clang++ -Xclang -include-pch -Xclang {pch} -c a.cpp')
    assert command.split() == ['clang++', '-c', 'a.cpp']
    assert dropped_pch == pch


def test_sanitise_compile_command_keeps_an_existing_cmake_pch_with_pch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pch = Path('cmake_pch.hxx.pch')
    pch.write_bytes(b'')
    command, dropped_pch = sanitise_compile_command(f'clang++ -Xclang -include-pch -Xclang {pch} -c a.cpp', pch=True)
    assert command.split() == ['clang++', '-Xclang', '-include-pch', '-Xclang', str(pch), '-c', 'a.cpp']
    assert dropped_pch is None


def test_sanitise_compile_command_drops_a_missing_cmake_pch_even_with_pch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pch = Path('cmake_pch.hxx.pch')
    command, dropped_pch = sanitise_compile_command(f'clang++ -Xclang -include-pch -Xclang {pch} -c a.cpp', pch=True)
    assert command.split() == ['clang++', '-c', 'a.cpp']
    assert dropped_pch == pch


def test_sanitise_compile_command_drops_a_cmake_pch_at_a_quoted_path():
    pch = Path('/build dir/CMakeFiles/x.dir/cmake_pch.hxx.pch')
    command, dropped_pch = sanitise_compile_command(f'clang++ -Xclang -include-pch -Xclang "{pch}" -c a.cpp')
    assert command.split() == ['clang++', '-c', 'a.cpp']
    assert dropped_pch == pch


def quoted(path: Path) -> str:
    return f'"{path}"' if ' ' in str(path) else str(path)


def cmake_pch_header(build: Path, prologue: str) -> Path:
    header = build / 'CMakeFiles' / 'x.dir' / 'cmake_pch.hxx'
    header.parent.mkdir(parents=True)
    header.write_text(f'/* generated by CMake */\n\n{prologue}\n#include "/src/sign.hpp"\n', encoding='utf-8')
    return header


def forced_include(command: str) -> Path:
    m = re.search(r'-include\s+(?:-Xclang\s+)?("[^"]*"|\S+)', command)
    assert m is not None, command
    return Path(m[1].strip('"'))


@pytest.mark.parametrize(
    'prologue', ['#pragma clang system_header', '#pragma GCC system_header', '#pragma system_header']
)
@pytest.mark.parametrize('flag', ['-Xclang -include -Xclang', '-include'])
@pytest.mark.parametrize('build_name', ['build', 'build dir'])
def test_unhide_cmake_pch_headers_includes_a_copy_without_the_prologue(tmp_path, prologue, flag, build_name):
    header = cmake_pch_header(tmp_path / build_name, prologue)
    original = header.read_text(encoding='utf-8')
    compile_db = [{'directory': str(tmp_path), 'command': f'c++ {flag} {quoted(header)} -c a.cpp', 'file': 'a.cpp'}]
    unhide_cmake_pch_headers(compile_db, tmp_path / 'scratch')
    command = compile_db[0]['command']
    assert command.startswith(f'c++ {flag} ') and command.endswith(' -c a.cpp'), command
    copy = forced_include(command)
    assert copy.is_relative_to(tmp_path / 'scratch')
    lines = copy.read_text(encoding='utf-8').splitlines()
    assert lines == ['/* generated by CMake */', '', '', '#include "/src/sign.hpp"']
    assert header.read_text(encoding='utf-8') == original


def test_unhide_cmake_pch_headers_leaves_a_header_without_a_prologue_alone(tmp_path):
    header = cmake_pch_header(tmp_path / 'build', '')
    command = f'c++ -include {quoted(header)} -c a.cpp'
    compile_db = [{'directory': str(tmp_path), 'command': command, 'file': 'a.cpp'}]
    unhide_cmake_pch_headers(compile_db, tmp_path / 'scratch')
    assert compile_db[0]['command'] == command


def test_unhide_cmake_pch_headers_leaves_a_command_that_loads_a_binary_pch_alone(tmp_path):
    header = cmake_pch_header(tmp_path / 'build', '#pragma clang system_header')
    pch = header.with_name(f'{header.name}.pch')
    command = f'clang++ -Xclang -include-pch -Xclang {quoted(pch)} -Xclang -include -Xclang {quoted(header)} -c a.cpp'
    compile_db = [{'directory': str(tmp_path), 'command': command, 'file': 'a.cpp'}]
    unhide_cmake_pch_headers(compile_db, tmp_path / 'scratch')
    assert compile_db[0]['command'] == command


def test_unhide_cmake_pch_headers_copies_a_header_once_for_every_unit_including_it(tmp_path):
    header = cmake_pch_header(tmp_path / 'build', '#pragma clang system_header')
    compile_db = [
        {'directory': str(tmp_path), 'command': f'c++ -include {quoted(header)} -c {name}', 'file': name}
        for name in ('a.cpp', 'b.cpp')
    ]
    unhide_cmake_pch_headers(compile_db, tmp_path / 'scratch')
    first, second = (forced_include(entry['command']) for entry in compile_db)
    assert first == second
    assert first != header


def test_each_scratch_directory_is_new_and_is_deleted_on_leaving_it(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'TEMP', tmp_path / 'clang-tidier')
    with scratch_directory() as first, scratch_directory() as second:
        assert first != second
        (first / 'compile_commands.json').write_text('[]', encoding='utf-8')
    assert not first.exists()
    assert not second.exists()
    with pytest.raises(KeyError), scratch_directory() as third:
        raise KeyError
    assert not third.exists()


@pytest.mark.skipif(os.name == 'nt', reason='the temp directory of windows belongs to one user')
def test_the_temp_directory_is_private_to_one_user(tmp_path, monkeypatch):
    assert paths.TEMP.name == f'clang-tidier-{os.getuid()}'
    monkeypatch.setattr(paths, 'TEMP', tmp_path / paths.TEMP.name)
    with scratch_directory():
        assert stat.S_IMODE(paths.TEMP.stat().st_mode) == 0o700


def test_a_temp_directory_that_cannot_be_created_is_a_fatal_error(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'TEMP', tmp_path / 'clang-tidier')
    paths.TEMP.write_bytes(b'')
    with pytest.raises(FatalError, match='could not create a directory in'), scratch_directory():
        pass


@pytest.fixture
def two_repositories(tmp_path) -> Path:
    for name in ('one', 'two'):
        (tmp_path / name / '.git').mkdir(parents=True)
    return tmp_path.resolve()


def test_gitignore_is_skipped_with_a_warning_when_git_is_missing(two_repositories, monkeypatch, capsys):
    monkeypatch.setattr(shutil, 'which', lambda name: None)
    sources = [two_repositories / 'one' / 'a.cpp']
    assert without_ignored(sources) == sources
    assert '.gitignore rules will not be respected' in capsys.readouterr().out


def test_git_runs_once_for_each_repository(two_repositories, monkeypatch):
    repositories = []

    def run(command, cwd, input, **_):
        repositories.append(cwd)
        ignored = [path + b'\0' for path in input.split(b'\0') if path.endswith(b'ignored.cpp')]
        return subprocess.CompletedProcess(command, 0 if ignored else 1, b''.join(ignored), b'')

    monkeypatch.setattr(shutil, 'which', lambda name: name)
    monkeypatch.setattr(subprocess, 'run', run)
    one, two = two_repositories / 'one', two_repositories / 'two'
    checked = [one / 'a.cpp', one / 'x' / 'b.cpp', one / 'y' / 'c.cpp', two / 'd.cpp', two_repositories / 'ignored.cpp']
    assert without_ignored([one / 'x' / 'ignored.cpp', *checked]) == checked
    assert repositories == [one, two]


def test_a_source_that_git_cannot_check_is_not_ignored(two_repositories, monkeypatch, capsys):
    a, b = (two_repositories / 'one' / name for name in ('a.cpp', 'b.cpp'))
    failure = subprocess.CompletedProcess([], 128, os.fsencode(a) + b'\0', b'fatal: some reason\n')
    monkeypatch.setattr(shutil, 'which', lambda name: name)
    monkeypatch.setattr(subprocess, 'run', lambda *_, **__: failure)
    assert without_ignored([a, b]) == [b]
    assert 'fatal: some reason' in capsys.readouterr().out


SOURCES = [Path('/src/a.cpp'), Path('/src/b.cpp'), Path('/src/sub/c.cpp')]


def test_filter_sources_without_filters_keeps_everything():
    assert filter_sources(SOURCES) == SOURCES
    assert filter_sources(SOURCES, [], []) == SOURCES


def test_filter_sources_include_keeps_any_match():
    assert filter_sources(SOURCES, include=['a[.]cpp', 'sub']) == [SOURCES[0], SOURCES[2]]


def test_filter_sources_exclude_drops_any_match():
    assert filter_sources(SOURCES, exclude=['b[.]cpp$', 'sub']) == [SOURCES[0]]


def test_filter_sources_exclude_wins_over_include():
    assert filter_sources(SOURCES, include=['cpp'], exclude=['a[.]cpp']) == SOURCES[1:]


def test_split_plugin_paths_accepts_semicolons_and_colons_on_posix(monkeypatch):
    monkeypatch.setattr(utils, 'IS_WINDOWS', False)
    assert split_plugin_paths(' /a/one.so ;/b/two.so:: /c/three.so ;') == ['/a/one.so', '/b/two.so', '/c/three.so']
    assert split_plugin_paths('') == []


def test_split_plugin_paths_keeps_drive_colons_on_windows(monkeypatch):
    monkeypatch.setattr(utils, 'IS_WINDOWS', True)
    assert split_plugin_paths(r'C:\p\one.dll;;D:\p\two.dll; ') == [r'C:\p\one.dll', r'D:\p\two.dll']


def test_find_upwards_finds_the_nearest_match(tmp_path):
    (tmp_path / 'clang_tidier_marker').write_text('outer', encoding='utf-8')
    (tmp_path / 'a' / 'clang_tidier_marker').parent.mkdir()
    (tmp_path / 'a' / 'clang_tidier_marker').write_text('inner', encoding='utf-8')
    deep = tmp_path / 'a' / 'b' / 'c'
    deep.mkdir(parents=True)
    assert find_upwards('clang_tidier_marker', start_dir=deep) == (tmp_path / 'a' / 'clang_tidier_marker').resolve()


def test_find_upwards_honours_the_files_and_directories_flags(tmp_path):
    (tmp_path / 'clang_tidier_marker_dir').mkdir()
    (tmp_path / 'clang_tidier_marker_file').write_text('', encoding='utf-8')
    assert find_upwards('clang_tidier_marker_dir', start_dir=tmp_path) is None
    assert find_upwards('clang_tidier_marker_dir', files=False, directories=True, start_dir=tmp_path) == (
        (tmp_path / 'clang_tidier_marker_dir').resolve()
    )
    assert find_upwards('clang_tidier_marker_file', files=False, directories=True, start_dir=tmp_path) is None


def test_find_upwards_returns_none_when_nothing_matches(tmp_path):
    assert find_upwards('clang-tidier-no-such-file-anywhere', start_dir=tmp_path) is None


def test_find_upwards_defaults_to_the_working_directory(tmp_path, monkeypatch):
    (tmp_path / 'clang_tidier_marker').write_text('', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    assert find_upwards('clang_tidier_marker') == (tmp_path / 'clang_tidier_marker').resolve()


def write_empty_compile_db(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'compile_commands.json').write_text('[]', encoding='utf-8')


def test_find_compile_db_prefers_the_given_directory(tmp_path):
    write_empty_compile_db(tmp_path)
    write_empty_compile_db(tmp_path / 'build')
    assert find_compile_db(tmp_path) == tmp_path / 'compile_commands.json'


def test_find_compile_db_picks_the_first_subdirectory_in_sorted_order(tmp_path, monkeypatch):
    for name in ('a', 'b', 'c'):
        write_empty_compile_db(tmp_path / name)
    (tmp_path / 'not_a_build').mkdir()
    iterdir = Path.iterdir
    monkeypatch.setattr(Path, 'iterdir', lambda self: iter(sorted(iterdir(self), reverse=True)))
    assert find_compile_db(tmp_path) == tmp_path / 'a' / 'compile_commands.json'


def test_find_compile_db_searches_upwards(tmp_path):
    write_empty_compile_db(tmp_path)
    deep = tmp_path / 'src' / 'module'
    deep.mkdir(parents=True)
    assert find_compile_db(deep) == (tmp_path / 'compile_commands.json').resolve()


def test_normalize_path_is_absolute_by_default(tmp_path):
    assert normalize_path(tmp_path / 'a' / '..' / 'b.cpp') == (tmp_path / 'b.cpp').resolve()


def test_normalize_path_can_be_relative(tmp_path, monkeypatch):
    assert normalize_path(tmp_path / 'sub' / 'b.cpp', relative_to=tmp_path, relative=True) == Path('sub', 'b.cpp')
    monkeypatch.chdir(tmp_path)
    assert normalize_path(tmp_path / 'sub' / 'b.cpp', relative=True) == Path('sub', 'b.cpp')


@pytest.fixture
def session_sources(tmp_path, monkeypatch) -> list[Path]:
    monkeypatch.setattr(paths, 'TEMP', tmp_path / 'temp')
    (tmp_path / 'temp').mkdir()
    sources = [tmp_path / name for name in ('a.cpp', 'b.cpp')]
    for source in sources:
        source.write_text('', encoding='utf-8')
    return sources


def open_session(sources: list[Path], **fingerprint) -> Session:
    return Session(sources[0].parent / 'compile_commands.json', fingerprint, sources, scratch=paths.TEMP)


def finish(session: Session, *passed: Path):
    for source in passed:
        session.record_passed(source)
    session.save()


def session_file() -> Path:
    (file,) = paths.TEMP.glob('session_*.json')
    return file


def test_a_session_is_saved_at_most_once_in_each_interval(session_sources, monkeypatch):
    now = 100.0
    monkeypatch.setattr(time, 'monotonic', lambda: now)

    def saved() -> list[str]:
        return list(json.loads(session_file().read_text(encoding='utf-8'))['passed'])

    session = open_session(session_sources)
    a, b = session_sources
    session.record_passed(a)
    assert saved() == []
    now += SAVE_INTERVAL
    session.record_passed(b)
    assert saved() == [str(a), str(b)]


def test_a_new_session_checks_every_source(session_sources):
    session = open_session(session_sources)
    assert session.description.startswith('Starting session')
    assert session.remaining == session_sources


def test_a_resumed_session_skips_sources_that_passed(session_sources):
    a, b = session_sources
    finish(open_session(session_sources), a)
    session = open_session(session_sources)
    assert session.description.startswith('Resuming session')
    assert session.remaining == [b]


def test_a_resumed_session_checks_a_source_that_changed_after_it_passed(session_sources):
    a, b = session_sources
    session = open_session(session_sources)
    finish(session, a, b)
    os.utime(a, ns=(1, 1))
    assert open_session(session_sources).remaining == [a]


def test_a_session_restarts_when_every_source_passed(session_sources):
    finish(open_session(session_sources), *session_sources)
    session = open_session(session_sources)
    assert session.description.startswith('Restarting session')
    assert session.remaining == session_sources


def test_a_session_restarts_when_its_fingerprint_changes(session_sources):
    finish(open_session(session_sources, plugins=['x'], hash='1'), session_sources[0])
    session = open_session(session_sources, plugins=['x'], hash='2')
    assert 'restarted because hash changed' in session.description
    assert session.remaining == session_sources


@pytest.mark.parametrize('content', ['', '{', '[]', '{}'])
def test_a_session_file_without_a_session_is_replaced(session_sources, content):
    finish(open_session(session_sources), session_sources[0])
    session_file().write_text(content, encoding='utf-8')
    assert open_session(session_sources).remaining == session_sources
    finish(open_session(session_sources), session_sources[0])
    assert open_session(session_sources).remaining == session_sources[1:]


def test_a_session_file_deleted_during_a_run_is_written_again(session_sources):
    session = open_session(session_sources)
    session_file().unlink()
    finish(session, session_sources[0])
    assert open_session(session_sources).remaining == session_sources[1:]


@pytest.mark.parametrize(
    'content,message',
    [
        ('[{,}]', 'could not read'),
        ('{}', 'expected array'),
        ('[1]', 'as JSON object; saw int'),
        ('[{"command": "c++ -c a.cpp"}]', 'to have key'),
    ],
)
def test_read_compile_db_rejects(tmp_path, content, message):
    compile_db = tmp_path / 'compile_commands.json'
    compile_db.write_text(content, encoding='utf-8')
    with pytest.raises(FatalError, match=message):
        read_compile_db(compile_db)


def test_read_compile_db_removes_duplicates_and_preserves_the_order(tmp_path):
    a = {'file': 'a.cpp', 'arguments': ['c++', 'a.cpp']}
    b = {'file': 'b.cpp', 'arguments': ['c++', 'b.cpp']}
    a_with_define = {'file': 'a.cpp', 'arguments': ['c++', '-DX', 'a.cpp']}
    compile_db = tmp_path / 'compile_commands.json'
    compile_db.write_text(json.dumps([b, a, dict(reversed(a.items())), a_with_define, b]), encoding='utf-8')
    assert read_compile_db(compile_db) == [b, a, a_with_define]


def test_filter_sources_rejects_an_invalid_regular_expression():
    with pytest.raises(FatalError, match='not a valid regular expression'):
        filter_sources(SOURCES, include=['['])


def test_plugins_from_the_command_line_must_exist(tmp_path):
    plugin = tmp_path / 'plugin.so'
    plugin.write_bytes(b'')
    assert plugins_from_command_line([str(plugin), f' {plugin} ', '']) == [plugin.resolve()]
    with pytest.raises(FatalError, match='did not exist or was not a file'):
        plugins_from_command_line([str(plugin), str(tmp_path / 'missing.so')])


def test_plugins_from_the_environment_are_ignored_when_missing(tmp_path, monkeypatch, capsys):
    plugin = tmp_path / 'plugin.so'
    plugin.write_bytes(b'')
    monkeypatch.setenv('CLANG_TIDY_PLUGINS', f'{plugin};{tmp_path / "missing.so"}')
    monkeypatch.setenv('CLANG_TIDIER_PLUGINS', str(plugin))
    assert plugins_from_environment() == [plugin.resolve()]
    output = capsys.readouterr().out
    assert output.count('it will be ignored') == 1
    assert 'missing.so' in output


def test_report_highlights_each_path_once_when_both_streams_have_content(tmp_path):
    src = (tmp_path / 'a.cpp').resolve()
    report = format_problems(src, f'{src}:1:1: warning: first [check-a]', f'{src}:2:2: warning: second [check-b]')
    assert report.startswith(f'\nProblems found in {bright(src)}:')
    assert bright(bright(src)) not in report
    assert report.count(bright(src)) == 3
    assert report.count(bright('warning:', colour='YELLOW')) == 2


def test_report_labels_only_lists_each_check_once(tmp_path):
    src = tmp_path / 'a.cpp'
    stdout = '\n'.join(
        [
            f'{src}:3:19: warning: statement should be inside braces [readability-braces-around-statements]',
            '    3 |     if (value < 0)',
            '      |                   ^',
            f'{src}:3:19: note: this is a note',
            f'{src}:12:5: warning: two checks [bugprone-x,misc-y]',
            f'{src}:14:5: warning: again [misc-y]',
        ]
    )
    report = format_problems(src, stdout, '', labels_only=True)
    assert report == '[bugprone-x]\n[misc-y]\n[readability-braces-around-statements]'


def test_report_labels_only_with_both_streams(tmp_path):
    src = tmp_path / 'a.cpp'
    report = format_problems(
        src, f'{src}:1:1: warning: a [check-a]', f'{src}:2:2: warning: b [check-b]', labels_only=True
    )
    assert report == '[check-a]\n[check-b]'


def test_report_labels_only_lists_errors(tmp_path):
    src = tmp_path / 'a.cpp'
    stdout = '\n'.join(
        [
            f"{src}:1:10: error: 'missing.hpp' file not found [clang-diagnostic-error]",
            '    1 | #include "missing.hpp"',
            f'{src}:2:1: warning: thing [check-a]',
            f'{src}:3:1: error: promoted [check-b,-warnings-as-errors]',
        ]
    )
    stderr = f'error: unknown argument [clang-diagnostic-error]\nerror: cannot find the plugin\nError while processing {src}.'
    report = format_problems(src, stdout, stderr, returncode=1, labels_only=True)
    assert report.splitlines() == [
        '[-warnings-as-errors]',
        '[check-a]',
        '[check-b]',
        '[clang-diagnostic-error]',
        'error: cannot find the plugin',
        'clang-tidy subprocess exited with code 1.',
    ]


def test_report_with_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = (tmp_path / 'a.cpp').resolve()
    header = (tmp_path / 'some dir' / 'b.hpp').resolve()
    stdout = '\n'.join(
        [
            f'{src}:1:1: warning: first [check-a]',
            f'{header}:2:2: warning: second [check-b]',
            f'{header}:3:3: note: {header} is not a location here',
            'c.hpp:4:4: error: third [check-c]',
        ]
    )
    report = format_problems(src, stdout, '', relative_paths=True).splitlines()
    assert report[1] == f'Problems found in {bright("a.cpp")}:'
    assert [line.split(' ')[0] for line in report[2:]] == [f'{bright("a.cpp")}:1:1:', 'some', 'some', 'c.hpp:4:4:']
    assert report[3].startswith(f'{Path("some dir", "b.hpp")}:2:2: ')
    assert report[4].endswith(f'{header} is not a location here')
    assert str(header) in format_problems(src, stdout, '').splitlines()[3]


def test_report_werror_promotes_warnings_to_errors(tmp_path):
    src = tmp_path / 'a.cpp'
    report = format_problems(src, f'{src}:1:1: warning: thing [check-a]', '', werror=True)
    assert f': {bright("error:", colour="RED")} thing {bright("[check-a]")}' in report
    assert 'warning:' not in report


def test_report_of_a_failed_run_without_output_names_the_exit_code(tmp_path):
    assert format_problems(tmp_path / 'a.cpp', '', '', returncode=3) == 'clang-tidy subprocess exited with code 3.'
    assert format_problems(tmp_path / 'a.cpp', '', '') == ''


def test_worker_count_survives_an_unknown_cpu_count(monkeypatch):
    monkeypatch.setattr(os, 'cpu_count', lambda: None)
    assert worker_count(None, 100) == 1
    assert worker_count(8, 100) == 1


def test_worker_count_defaults_to_the_cpu_count(monkeypatch):
    monkeypatch.setattr(os, 'cpu_count', lambda: 16)
    assert worker_count(None, 100) == 16
    assert worker_count(None, 3) == 3


def test_worker_count_is_bounded_by_threads_and_jobs(monkeypatch):
    monkeypatch.setattr(os, 'cpu_count', lambda: 16)
    assert worker_count(4, 100) == 4
    assert worker_count(32, 3) == 3
    assert worker_count(32, 100) == 16
    assert worker_count(0, 3) == 1
