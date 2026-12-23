# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Optional

import pytest
from conftest import FIXTURES, REPO, write_compile_db

from clang_tidier import paths

CLEAN = r'[/\\]clean[.]cpp$'
VIOLATION = r'[/\\]violation[.]cpp$'
RUNNING_ONE_FILE = re.compile(r'^Running clang-tidy(-[0-9]+)? on 1 file$', re.MULTILINE)
RUNNING_TWO_FILES = re.compile(r'^Running clang-tidy(-[0-9]+)? on 2 files$', re.MULTILINE)
FOUND_PROBLEMS_IN_ONE_FILE = re.compile(r'^clang-tidy(-[0-9]+)? found problems in 1 file[.]$', re.MULTILINE)
BRACES_IN_SIGN_HPP = re.compile(r'sign[.]hpp:[0-9]+:[0-9]+: warning: statement should be inside braces')


def output(result: subprocess.CompletedProcess) -> str:
    return f'{result.stdout}\n{result.stderr}'


def files_without_problems(result: subprocess.CompletedProcess) -> list[str]:
    return sorted(re.findall(r'^No problems found in (.+)[.]$', result.stdout, flags=re.MULTILINE))


def test_version_matches_the_version_file(run_cli):
    result = run_cli('--version')
    assert result.returncode == 0, output(result)
    assert result.stdout.strip() == (REPO / 'VERSION').read_text(encoding='utf-8').strip()


def test_help_for_boolean_options_is_the_same_on_every_python_version(run_cli):
    result = run_cli('--help')
    assert result.returncode == 0, output(result)
    assert '(default: True)' not in result.stdout
    assert '(default: False)' not in result.stdout


def test_the_usage_in_the_readme_matches_the_help(run_cli):
    result = run_cli('--help', env={'COLUMNS': '120'})
    assert result.returncode == 0, output(result)
    # the line breaks and one heading depend on the python version
    actual = result.stdout.replace('__main__.py', 'clang-tidier').replace('optional arguments:', 'options:').split()
    readme = (REPO / 'README.md').read_text(encoding='utf-8')
    documented = readme[readme.index('usage: clang-tidier') :].split('```')[0].split()
    version_line = ['v' + (REPO / 'VERSION').read_text(encoding='utf-8').strip(), '-', 'github.com/marzer/clang-tidier']
    assert actual == documented + version_line


@pytest.mark.parametrize(
    'packages,dist_info_beside,pyproject,expected',
    [
        ('deps', False, True, '9.8.7'),
        ('src', True, True, '9.8.7'),
        ('src', False, False, '9.8.7'),
        ('src', False, True, '3.2.0'),
    ],
    ids=['copy_outside_src', 'target_install_into_src', 'src_without_pyproject', 'source_tree'],
)
def test_the_version_file_is_read_only_from_a_source_tree(
    run_cli, tmp_path, packages, dist_info_beside, pyproject, expected
):
    host = tmp_path / 'host'
    shutil.copytree(
        REPO / 'src' / 'clang_tidier', host / packages / 'clang_tidier', ignore=shutil.ignore_patterns('__pycache__')
    )
    if pyproject:
        (host / 'pyproject.toml').write_text('', encoding='utf-8')
    (host / 'VERSION').write_text('3.2.0\n', encoding='utf-8')
    site = host / packages if dist_info_beside else tmp_path / 'site'
    metadata = site / 'clang_tidier-9.8.7.dist-info' / 'METADATA'
    metadata.parent.mkdir(parents=True)
    metadata.write_text('Metadata-Version: 2.1\nName: clang-tidier\nVersion: 9.8.7\n', encoding='utf-8')
    result = run_cli(
        '--version',
        entry=['-c', 'from clang_tidier.main import main; main()'],
        env={'PYTHONPATH': os.pathsep.join([str(host / packages), str(tmp_path / 'site')])},
    )
    assert result.returncode == 0, output(result)
    assert result.stdout.strip() == expected


def test_clean_translation_unit_exits_0(clang_tidy, run_cli, project):
    result = run_cli(project, '--external', '--relative-paths', '--include', CLEAN, cwd=project)
    assert result.returncode == 0, output(result)
    assert RUNNING_ONE_FILE.search(result.stdout)
    assert files_without_problems(result) == ['clean.cpp']


def test_violation_exits_1_and_names_the_check(clang_tidy, run_cli, project):
    result = run_cli(project, '--external', '--include', VIOLATION)
    assert result.returncode == 1, output(result)
    assert RUNNING_ONE_FILE.search(result.stdout)
    assert 'statement should be inside braces [readability-braces-around-statements]' in result.stdout
    assert FOUND_PROBLEMS_IN_ONE_FILE.search(result.stdout)


def test_violation_with_labels_only_prints_just_the_label(clang_tidy, run_cli, project):
    result = run_cli(project, '--external', '--labels-only', '--include', VIOLATION)
    assert result.returncode == 1, output(result)
    assert result.stdout == '[readability-braces-around-statements]\n'


def test_fix_applies_the_fixes_and_counts_the_file_as_clean(clang_tidy, run_cli, project):
    original = (project / 'violation.cpp').read_text(encoding='utf-8')
    result = run_cli(project, '--external', '--fix', '--include', VIOLATION)
    assert result.returncode == 0, output(result)
    assert (project / 'violation.cpp').read_text(encoding='utf-8') != original
    result = run_cli(project, '--external', '--no-session')
    assert result.returncode == 0, output(result)
    assert RUNNING_TWO_FILES.search(result.stdout)


def test_fix_without_clang_apply_replacements_still_applies_the_fixes(clang_tidy, run_cli, project, tmp_path):
    tools = tmp_path / 'tools'
    tools.mkdir()
    try:
        (tools / Path(clang_tidy).name).symlink_to(clang_tidy)
    except OSError:
        pytest.skip('could not link clang-tidy')
    original = (project / 'violation.cpp').read_text(encoding='utf-8')
    result = run_cli(project, '--external', '--fix', '--include', VIOLATION, env={'PATH': str(tools)})
    assert result.returncode == 0, output(result)
    assert (project / 'violation.cpp').read_text(encoding='utf-8') != original


@pytest.fixture
def shared_header_project(tmp_path) -> Path:
    directory = tmp_path / 'shared'
    directory.mkdir()
    (directory / '.clang-tidy').write_text(
        "Checks: '-*,readability-braces-around-statements'\nHeaderFilterRegex: '.*'\n", encoding='utf-8'
    )
    (directory / 'sign.hpp').write_text(
        '#pragma once\n\ninline int sign(int value)\n{\n    if (value < 0)\n        return -1;\n    return 1;\n}\n',
        encoding='utf-8',
    )
    for name in ('a', 'b'):
        (directory / f'{name}.cpp').write_text(
            f'#include "sign.hpp"\n\nint {name}(int value)\n{{\n    return sign(value);\n}}\n', encoding='utf-8'
        )
    write_compile_db(directory)
    return directory


def test_fix_applies_a_fix_to_a_header_two_sources_share_once(
    clang_tidy, clang_apply_replacements, run_cli, shared_header_project
):
    header = shared_header_project / 'sign.hpp'
    original = header.read_text(encoding='utf-8')
    result = run_cli(shared_header_project, '--external', '--no-session', '--fix', '--threads', '2')
    assert result.returncode == 0, output(result)
    fixed = header.read_text(encoding='utf-8')
    assert fixed.count('{') == original.count('{') + 1
    assert fixed.count('}') == original.count('}') + 1
    result = run_cli(shared_header_project, '--external', '--no-session')
    assert result.returncode == 0, output(result)


def test_relative_paths_applies_to_headers(clang_tidy, run_cli, shared_header_project):
    result = run_cli(shared_header_project, '--external', '--relative-paths', cwd=shared_header_project)
    assert result.returncode == 1, output(result)
    assert re.search(r'^ *sign[.]hpp:5:[0-9]+: warning:', result.stdout, re.MULTILINE), output(result)
    assert str(shared_header_project / 'sign.hpp') not in result.stdout


@pytest.fixture
def latin_1_project(tmp_path) -> Path:
    directory = tmp_path / 'latin_1'
    directory.mkdir()
    (directory / '.clang-tidy').write_text("Checks: '-*,readability-simplify-boolean-expr'\n", encoding='utf-8')
    (directory / 'latin_1.cpp').write_bytes(
        b"bool is_e_acute(int c)\n{\n    if (c == '\xe9') return true; else return false;\n}\n"
    )
    shutil.copy(FIXTURES / 'clean.cpp', directory)
    write_compile_db(directory)
    return directory


def test_a_finding_that_is_not_utf_8_is_reported(clang_tidy, run_cli, latin_1_project):
    result = run_cli(latin_1_project, '--external', '--no-session', '--relative-paths', cwd=latin_1_project)
    assert result.returncode == 1, output(result)
    assert '[readability-simplify-boolean-expr]' in result.stdout
    assert files_without_problems(result) == ['clean.cpp']


def test_a_finding_that_the_output_encoding_cannot_represent_is_reported(clang_tidy, run_cli, project):
    source = project / 'violation.cpp'
    text = source.read_text(encoding='utf-8').replace('if (value < 0)', 'if (value < 0) // \u6f22')
    source.write_text(text, encoding='utf-8')
    result = run_cli(project, '--external', '--include', VIOLATION, env={'PYTHONIOENCODING': 'cp1252'})
    assert result.returncode == 1, output(result)
    assert 'if (value < 0) // ?' in result.stdout
    assert '[readability-braces-around-statements]' in result.stdout


def test_fix_does_not_change_a_source_whose_fix_is_not_utf_8(
    clang_tidy, clang_apply_replacements, run_cli, latin_1_project
):
    source = latin_1_project / 'latin_1.cpp'
    original = source.read_bytes()
    result = run_cli(latin_1_project, '--external', '--fix', '--relative-paths', cwd=latin_1_project)
    assert result.returncode == 1, output(result)
    assert 'the fixes for latin_1.cpp were not applied' in result.stdout
    assert source.read_bytes() == original


def test_flags_with_values_do_not_break_the_compile_command(clang_tidy, run_cli, project):
    flags = ['-Wformat=2', '-Wp,-DX=1', '-Wa,--noexecstack', '-Wl,-z,now', '-fsanitize=address,undefined']
    write_compile_db(project, flags)
    result = run_cli(project, '--external', '--no-session', '--include', CLEAN)
    assert result.returncode == 0, output(result)


def test_a_compile_db_with_arguments_is_checked(clang_tidy, run_cli, tmp_path):
    source = tmp_path / 'define.cpp'
    source.write_text(r'static_assert(sizeof(TEXT) == sizeof("a \"b\" \\c"), "");' + '\n', encoding='utf-8')
    (tmp_path / '.clang-tidy').write_text("Checks: '-*,readability-braces-around-statements'\n", encoding='utf-8')
    arguments = ['c++', '-std=c++17', '-Wformat=2', r'-DTEXT="a \"b\" \\c"', '-c', str(source)]
    (tmp_path / 'compile_commands.json').write_text(
        json.dumps([{'directory': str(tmp_path), 'arguments': arguments, 'file': str(source)}]), encoding='utf-8'
    )
    result = run_cli(tmp_path, '--external')
    assert result.returncode == 0, output(result)
    assert files_without_problems(result) == [str(source)]


def test_batch_runs_every_nth_file(clang_tidy, run_cli, project):
    for name in ('a', 'b', 'c'):
        shutil.copy(project / 'clean.cpp', project / f'{name}.cpp')
    write_compile_db(project)
    result = run_cli(project, '--external', '--relative-paths', '--batch', '2/2', cwd=project)
    assert result.returncode == 0, output(result)
    assert files_without_problems(result) == ['b.cpp', 'clean.cpp']


def test_include_and_exclude_select_sources(clang_tidy, run_cli, project):
    included = run_cli(project, '--external', '--no-session', '--relative-paths', '--include', VIOLATION, cwd=project)
    assert included.returncode == 1, output(included)
    assert 'clean.cpp' not in included.stdout
    excluded = run_cli(project, '--external', '--no-session', '--relative-paths', '--exclude', VIOLATION, cwd=project)
    assert excluded.returncode == 0, output(excluded)
    assert files_without_problems(excluded) == ['clean.cpp']
    assert 'violation.cpp' not in excluded.stdout


def test_a_resumed_session_skips_files_that_passed(clang_tidy, run_cli, project):
    first = run_cli(project, '--external')
    assert first.returncode == 1, output(first)
    assert 'Starting session' in first.stdout
    assert RUNNING_TWO_FILES.search(first.stdout)
    second = run_cli(project, '--external')
    assert second.returncode == 1, output(second)
    assert 'Resuming session' in second.stdout
    assert RUNNING_ONE_FILE.search(second.stdout)
    assert 'clean.cpp' not in second.stdout


def test_a_run_without_a_session_leaves_the_saved_one_alone(clang_tidy, run_cli, project, tmp_path):
    def saved_sessions() -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in (tmp_path / paths.TEMP.name).glob('session_*.json')}

    first = run_cli(project, '--external')
    assert 'Starting session' in first.stdout, output(first)
    saved = saved_sessions()
    assert len(saved) == 1
    unsessioned = run_cli(project, '--external', '--no-session')
    assert unsessioned.returncode == 1, output(unsessioned)
    assert saved_sessions() == saved
    resumed = run_cli(project, '--external')
    assert 'Resuming session' in resumed.stdout, output(resumed)
    assert RUNNING_ONE_FILE.search(resumed.stdout)


def test_sources_in_external_locations_are_skipped_without_external(run_cli, tmp_path):
    directory = tmp_path / '_deps' / 'fixtures'
    shutil.copytree(FIXTURES, directory)
    write_compile_db(directory)
    result = run_cli(directory)
    assert result.returncode == 0, output(result)
    assert 'no work to do.' in result.stdout


def test_compile_db_that_is_not_an_array_is_named_in_the_error(run_cli, tmp_path):
    (tmp_path / 'compile_commands.json').write_text('{}', encoding='utf-8')
    result = run_cli(tmp_path)
    assert (result.returncode & 0xFF) == 255, output(result)
    assert 'expected array at root of compile_commands.json; saw dict' in result.stderr


def test_gitignore_is_honoured_when_git_is_a_file(clang_tidy, git, run_cli, project, tmp_path):
    subprocess.run(
        [git, 'init', '--quiet', '--separate-git-dir', str(tmp_path / 'gitdir'), str(project)],
        check=True,
        capture_output=True,
    )
    assert (project / '.git').is_file()
    (project / '.gitignore').write_text('violation.cpp\n', encoding='utf-8')
    result = run_cli(project, '--external', '--relative-paths', cwd=project)
    assert result.returncode == 0, output(result)
    assert files_without_problems(result) == ['clean.cpp']
    assert 'violation.cpp' not in result.stdout


def test_no_gitignore_checks_sources_git_ignores(clang_tidy, git, run_cli, project):
    subprocess.run([git, 'init', '--quiet', str(project)], check=True, capture_output=True)
    (project / '.gitignore').write_text('violation.cpp\n', encoding='utf-8')
    result = run_cli(project, '--external', '--no-gitignore', '--relative-paths', cwd=project)
    assert result.returncode == 1, output(result)
    assert files_without_problems(result) == ['clean.cpp']
    assert 'violation.cpp' in result.stdout


def test_sources_in_a_directory_git_ignores_are_skipped(clang_tidy, git, run_cli, tmp_path):
    repo = tmp_path / 'repo'
    generated = repo / 'generated'
    shutil.copytree(FIXTURES, generated)
    write_compile_db(generated)
    subprocess.run([git, 'init', '--quiet', str(repo)], check=True, capture_output=True)
    (repo / '.gitignore').write_text('generated/\n', encoding='utf-8')
    skipped = run_cli(generated, '--external')
    assert skipped.returncode == 0, output(skipped)
    assert 'no work to do.' in skipped.stdout
    checked = run_cli(generated, '--external', '--no-gitignore')
    assert checked.returncode == 1, output(checked)
    assert 'violation.cpp' in checked.stdout


def test_gitignore_is_honoured_when_the_build_directory_is_outside_the_repository(
    clang_tidy, git, run_cli, project, tmp_path
):
    subprocess.run([git, 'init', '--quiet', str(project)], check=True, capture_output=True)
    (project / '.gitignore').write_text('violation.cpp\n', encoding='utf-8')
    build = tmp_path / 'build'
    build.mkdir()
    shutil.move(project / 'compile_commands.json', build)
    result = run_cli(build, '--external', '--relative-paths', cwd=project)
    assert result.returncode == 0, output(result)
    assert files_without_problems(result) == ['clean.cpp']
    assert 'violation.cpp' not in result.stdout


def test_gitignore_with_tracked_files_nested_repositories_and_unusual_names(
    git, run_cli, tmp_path, stand_in_clang_tidy
):
    repo = tmp_path / 'repo'
    ignored = ['gen/a.cpp', 'gen/deep/b.cpp', 'some dir/\u00e9.tmp.cpp', 'src/#c.tmp.cpp']
    checked = ['gen/tracked.cpp', 'nested/d.tmp.cpp', 'some dir/\u00e9.cpp', 'src/#c.cpp']
    for name in ignored + checked:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text('', encoding='utf-8')
    for directory in (repo, repo / 'nested'):
        subprocess.run([git, 'init', '--quiet', str(directory)], check=True, capture_output=True)
    subprocess.run([git, 'add', '--force', 'gen/tracked.cpp'], cwd=repo, check=True, capture_output=True)
    (repo / '.gitignore').write_text('gen/\n*.tmp.cpp\n', encoding='utf-8')
    write_compile_db(repo)
    tools = stand_in_clang_tidy('exit 0\n')
    result = run_cli(repo, '--external', '--relative-paths', cwd=repo, env={'PATH': prepend_to_path(tools)})
    assert result.returncode == 0, output(result)
    assert files_without_problems(result) == checked


def configure(source: Path, build: Path, compiler: Optional[str] = None) -> Path:
    cmake = shutil.which('cmake')
    if cmake is None:
        pytest.skip('cmake was not found')
    if compiler is not None and shutil.which(compiler) is None:
        pytest.skip(f'{compiler} was not found')
    generator = os.environ.get('CMAKE_GENERATOR', 'Visual Studio' if os.name == 'nt' else 'Unix Makefiles')
    if not re.search(r'Ninja|Makefiles', generator):
        pytest.skip(f'the {generator} generator does not export compile commands')
    options = [f'-DCMAKE_CXX_COMPILER={compiler}'] if compiler is not None else []
    result = subprocess.run(
        [cmake, '-S', str(source), '-B', str(build), *options], capture_output=True, encoding='utf-8'
    )
    assert result.returncode == 0, output(result)
    return build


def test_cmake_generated_compile_db_is_analysed(clang_tidy, run_cli, tmp_path):
    build = configure(REPO / 'tests' / 'test_project', tmp_path / 'build')
    result = run_cli(build, '--external')
    assert result.returncode == 0, output(result)
    assert RUNNING_ONE_FILE.search(result.stdout)
    assert files_without_problems(result) == [str((REPO / 'tests' / 'test_project' / 'main.cpp').resolve())]


@pytest.fixture
def pch_project(tmp_path) -> Path:
    directory = tmp_path / 'pch_project'
    shutil.copytree(REPO / 'tests' / 'test_pch_project', directory)
    return directory


@pytest.mark.parametrize('compiler', ['g++', 'clang++'])
@pytest.mark.parametrize('build_name', ['build', 'build dir'])
def test_a_header_reached_through_a_cmake_pch_is_checked(clang_tidy, run_cli, pch_project, compiler, build_name):
    build = configure(pch_project, pch_project / build_name, compiler)
    result = run_cli(build, '--external', '--no-session')
    assert result.returncode == 1, output(result)
    assert RUNNING_ONE_FILE.search(result.stdout)
    assert len(BRACES_IN_SIGN_HPP.findall(result.stdout)) == 1, output(result)


@pytest.mark.parametrize('compiler', ['g++', 'clang++'])
def test_with_pch_the_pch_compiland_checks_the_headers_it_holds(clang_tidy, run_cli, pch_project, compiler):
    build = configure(pch_project, pch_project / 'build', compiler)
    result = run_cli(build, '--external', '--no-session', '--pch')
    assert result.returncode == 1, output(result)
    assert RUNNING_TWO_FILES.search(result.stdout)
    assert len(BRACES_IN_SIGN_HPP.findall(result.stdout)) == 2, output(result)


def test_werror_stops_at_the_first_file_with_a_problem(clang_tidy, run_cli, project):
    for name in ('a', 'b', 'c'):
        shutil.copy(project / 'violation.cpp', project / f'{name}.cpp')
    write_compile_db(project)
    result = run_cli(project, '--external', '--werror', '--threads', '1')
    assert result.returncode == 1, output(result)
    assert result.stdout.count('Problems found in') == 1
    assert 'error: statement should be inside braces' in result.stdout


@pytest.mark.parametrize('args', [['--include', '['], ['--exclude', '['], ['--batch', '3/2']])
def test_a_mistake_on_the_command_line_is_not_reported_as_a_bug(run_cli, project, args):
    result = run_cli(project, '--external', *args)
    assert (result.returncode & 0xFF) == 255, output(result)
    assert result.stderr.startswith('error:')
    assert 'internal bug' not in result.stderr


def prepend_to_path(directory: Path) -> str:
    return f'{directory}{os.pathsep}{os.environ["PATH"]}'


def wait_for(path: Path, process: subprocess.Popen):
    deadline = time.monotonic() + 60
    while not path.exists():
        assert process.poll() is None, ''.join(process.communicate())
        assert time.monotonic() < deadline, 'the run never reached clang-tidy'
        time.sleep(0.05)


def test_a_clang_tidy_that_crashes_is_reported_once(run_cli, project, stand_in_clang_tidy):
    tools = stand_in_clang_tidy('kill -9 $$\n')
    result = run_cli(project, '--external', '--include', CLEAN, env={'PATH': prepend_to_path(tools)})
    assert (result.returncode & 0xFF) == 255, output(result)
    assert output(result).count('exited with code -9') == 1


def test_ctrl_c_exits_130(start_cli, project, tmp_path, stand_in_clang_tidy):
    tools = stand_in_clang_tidy('touch "$STARTED"\nexec sleep 60\n')
    started = tmp_path / 'started'
    process = start_cli(project, '--external', env={'PATH': prepend_to_path(tools), 'STARTED': str(started)})
    wait_for(started, process)
    # a terminal signals every process in the foreground group
    os.killpg(process.pid, signal.SIGINT)
    stdout, stderr = process.communicate(timeout=30)
    assert process.returncode == 130, f'{stdout}\n{stderr}'
    assert 'Interrupted' in stdout
    assert stderr == ''
    assert list((tmp_path / paths.TEMP.name).glob('run_*')) == []


def test_a_run_after_ctrl_c_skips_the_files_that_passed(start_cli, run_cli, project, tmp_path, stand_in_clang_tidy):
    tools = stand_in_clang_tidy(
        'case "$*" in *violation.cpp)\n[ -e "$STARTED" ] || { touch "$STARTED"; exec sleep 60; }\nesac\n'
    )
    started = tmp_path / 'started'
    env = {'PATH': prepend_to_path(tools), 'STARTED': str(started)}
    process = start_cli(project, '--external', '--threads', '1', env=env)
    assert process.stdout is not None
    while 'No problems found in' not in process.stdout.readline():
        assert process.poll() is None
    wait_for(started, process)
    os.killpg(process.pid, signal.SIGINT)
    assert process.wait(timeout=30) == 130
    resumed = run_cli(project, '--external', env=env)
    assert resumed.returncode == 0, output(resumed)
    assert 'Resuming session' in resumed.stdout
    assert files_without_problems(resumed) == [str(project / 'violation.cpp')]


def test_fix_without_clang_apply_replacements_runs_one_file_at_a_time(run_cli, project, tmp_path, stand_in_clang_tidy):
    tools = stand_in_clang_tidy(
        'PATH=/usr/bin:/bin\nmkdir "$RUNNING" || touch "$OVERLAP"\nsleep 0.5\nrmdir "$RUNNING" || true\n'
    )
    overlap = tmp_path / 'overlap'
    env = {'PATH': str(tools), 'RUNNING': str(tmp_path / 'running'), 'OVERLAP': str(overlap)}
    result = run_cli(project, '--external', '--fix', '--threads', '2', env=env)
    assert result.returncode == 0, output(result)
    assert RUNNING_TWO_FILES.search(result.stdout)
    assert 'could not detect clang-apply-replacements' in result.stdout
    assert not overlap.exists()


def test_a_run_keeps_its_compile_db_while_another_run_over_it_finishes(
    start_cli, run_cli, project, tmp_path, stand_in_clang_tidy
):
    tools = stand_in_clang_tidy(
        'for arg in "$@"; do\n'
        '    case "$arg" in -p=*) db="${arg#-p=}/compile_commands.json" ;; esac\n'
        '    source="$arg"\n'
        'done\n'
        'case "$source" in\n'
        '    *clean.cpp)\n'
        '        touch "$HELD"\n'
        '        while [ ! -e "$RELEASE" ]; do sleep 0.05; done\n'
        '        ;;\n'
        'esac\n'
        'grep -F -q "$source" "$db" 2>/dev/null || echo "$source:1:1: error: no compile command for this file"\n'
    )
    held = tmp_path / 'held'
    release = tmp_path / 'release'
    env = {'PATH': prepend_to_path(tools), 'HELD': str(held), 'RELEASE': str(release)}
    first = start_cli(project, '--external', '--no-session', '--include', CLEAN, env=env)
    try:
        wait_for(held, first)
        second = run_cli(project, '--external', '--no-session', '--include', VIOLATION, env=env)
        assert second.returncode == 0, output(second)
    finally:
        release.touch()
    stdout, stderr = first.communicate(timeout=60)
    result = subprocess.CompletedProcess(first.args, first.returncode, stdout, stderr)
    assert result.returncode == 0, output(result)
    assert files_without_problems(result) == [str((project / 'clean.cpp').resolve())]
    assert list((tmp_path / paths.TEMP.name).glob('run_*')) == []
