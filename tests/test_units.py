#!/usr/bin/env python3
# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import importlib
import json
import os
import re
import threading
from pathlib import Path

import pytest

from clang_tidier.colour import bright
from clang_tidier.main import (
    clean_clang_tidy_output,
    drop_note_fixes,
    every_diagnostic_has_a_fix,
    filter_sources,
    find_compile_db,
    find_upwards,
    format_problems,
    header_filter_args,
    make_clang_tidy_command,
    misreads_header_filters,
    normalize_path,
    parse_batch,
    parse_clang_tidy_version,
    record_file_completed,
    sanitise_compile_command,
    scratch_directory,
    split_plugin_paths,
    unhide_cmake_pch_headers,
    worker_count,
)
from clang_tidier.version import VERSION, VERSION_STRING

cli = importlib.import_module('clang_tidier.main')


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
    with pytest.raises(ValueError, match=message):
        parse_batch(text)


def test_sanitise_compile_command_strips_flags_clang_tidy_chokes_on():
    command, dropped_pch = sanitise_compile_command(
        ' g++ -I/inc -DFOO=1 -std=c++17 -Wall -Wextra -Werror=format -Wno-unused -fsanitize=address'
        ' -Wl,--as-needed -ftime-trace -fno-pch-codegen -static-asan -ggdb3 -s -o a.o -c a.cpp '
    )
    assert command.split() == ['g++', '-I/inc', '-DFOO=1', '-std=c++17', '-o', 'a.o', '-c', 'a.cpp']
    assert command == command.strip()
    assert dropped_pch is None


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
    monkeypatch.setattr(cli.paths, 'TEMP', tmp_path / 'clang-tidier')
    with scratch_directory() as first, scratch_directory() as second:
        assert first != second
        (first / 'compile_commands.json').write_text('[]', encoding='utf-8')
    assert not first.exists()
    assert not second.exists()
    with pytest.raises(KeyError), scratch_directory() as third:
        raise KeyError
    assert not third.exists()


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
    monkeypatch.setattr(cli, 'IS_WINDOWS', False)
    assert split_plugin_paths(' /a/one.so ;/b/two.so:: /c/three.so ;') == ['/a/one.so', '/b/two.so', '/c/three.so']
    assert split_plugin_paths('') == []


def test_split_plugin_paths_keeps_drive_colons_on_windows(monkeypatch):
    monkeypatch.setattr(cli, 'IS_WINDOWS', True)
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
def session_lock(monkeypatch):
    monkeypatch.setattr(cli, 'SESSION_FILE_LOCK', threading.Lock())


@pytest.mark.usefixtures('session_lock')
@pytest.mark.parametrize('initial', [None, '', ' \n'])
def test_record_file_completed_starts_a_session_when_the_file_is_missing_or_empty(tmp_path, initial):
    session_file = tmp_path / 'session.json'
    if initial is not None:
        session_file.write_text(initial, encoding='utf-8')
    record_file_completed(session_file, tmp_path / 'a.cpp')
    session = json.loads(session_file.read_text(encoding='utf-8'))
    assert session == {'sources': {str(tmp_path / 'a.cpp'): {'completed': True}}}


@pytest.mark.usefixtures('session_lock')
def test_record_file_completed_keeps_the_rest_of_the_session(tmp_path):
    session_file = tmp_path / 'session.json'
    a = str(tmp_path / 'a.cpp')
    b = str(tmp_path / 'b.cpp')
    session_file.write_text(
        json.dumps({'id': 'x', 'sources': {a: {'completed': False, 'modified': 1}, b: {'completed': False}}}),
        encoding='utf-8',
    )
    record_file_completed(session_file, tmp_path / 'a.cpp')
    session = json.loads(session_file.read_text(encoding='utf-8'))
    assert session == {'id': 'x', 'sources': {a: {'completed': True, 'modified': 1}, b: {'completed': False}}}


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
    monkeypatch.setattr(cli, 'IS_WINDOWS', False)
    assert worker_count(None, 100) == 16
    assert worker_count(None, 3) == 3


def test_worker_count_is_bounded_by_threads_and_jobs(monkeypatch):
    monkeypatch.setattr(os, 'cpu_count', lambda: 16)
    monkeypatch.setattr(cli, 'IS_WINDOWS', False)
    assert worker_count(4, 100) == 4
    assert worker_count(32, 3) == 3
    assert worker_count(32, 100) == 16
    assert worker_count(0, 3) == 1


def test_worker_count_is_capped_at_61_on_windows(monkeypatch):
    monkeypatch.setattr(os, 'cpu_count', lambda: 128)
    monkeypatch.setattr(cli, 'IS_WINDOWS', True)
    assert worker_count(128, 1000) == 61
    monkeypatch.setattr(cli, 'IS_WINDOWS', False)
    assert worker_count(128, 1000) == 128
