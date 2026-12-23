# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / 'tests' / 'fixtures'


def write_compile_db(directory: Path, flags=()) -> Path:
    join = subprocess.list2cmdline if os.name == 'nt' else shlex.join
    db = directory / 'compile_commands.json'
    db.write_text(
        json.dumps(
            [
                {
                    'directory': str(directory),
                    'command': join(
                        ['c++', '-std=c++17', *flags, '-c', str(source), '-o', str(source.with_suffix('.o'))]
                    ),
                    'file': str(source),
                }
                for source in sorted(directory.rglob('*.cpp'))
            ],
            indent='\t',
        ),
        encoding='utf-8',
    )
    return db


@pytest.fixture(scope='session')
def clang_tidy() -> str:
    for name in ['clang-tidy'] + [f'clang-tidy-{v}' for v in range(50, 6, -1)]:
        exe = shutil.which(name)
        if exe is not None:
            return exe
    pytest.skip('clang-tidy was not found')


@pytest.fixture(scope='session')
def clang_apply_replacements() -> str:
    for name in ['clang-apply-replacements'] + [f'clang-apply-replacements-{v}' for v in range(50, 6, -1)]:
        exe = shutil.which(name)
        if exe is not None:
            return exe
    pytest.skip('clang-apply-replacements was not found')


@pytest.fixture(scope='session')
def git() -> str:
    exe = shutil.which('git')
    if exe is None:
        pytest.skip('git was not found')
    return exe


@pytest.fixture
def project(tmp_path) -> Path:
    directory = tmp_path / 'project'
    shutil.copytree(FIXTURES, directory)
    write_compile_db(directory)
    return directory


@pytest.fixture
def stand_in_clang_tidy(tmp_path):
    if os.name == 'nt':
        pytest.skip('the stand-in clang-tidy is a shell script')

    def write(script: str) -> Path:
        exe = tmp_path / 'bin' / 'clang-tidy'
        exe.parent.mkdir()
        exe.write_text(
            f'#!/bin/sh\nif [ "$1" = "--version" ]; then\n    echo "LLVM version 18.1.8"\n    exit 0\nfi\n{script}',
            encoding='utf-8',
        )
        exe.chmod(0o755)
        return exe.parent

    return write


def cli_process(tmp_path: Path, args, cwd=None, env=None, entry=None) -> dict[str, Any]:
    inherited = {
        k: v for k, v in os.environ.items() if k not in ('PYCHARM_HOSTED', 'CLANG_TIDY_PLUGINS', 'CLANG_TIDIER_PLUGINS')
    }
    return {
        'args': [sys.executable, *(entry or [str(REPO / 'src' / '__main__.py')]), *[str(a) for a in args]],
        'cwd': str(cwd or tmp_path),
        'env': {**inherited, 'TMPDIR': str(tmp_path), **(env or {})},
        'encoding': 'utf-8',
    }


@pytest.fixture
def run_cli(tmp_path):
    def run(*args, cwd=None, env=None, entry=None) -> subprocess.CompletedProcess:
        return subprocess.run(**cli_process(tmp_path, args, cwd, env, entry), capture_output=True, timeout=300)

    return run


@pytest.fixture
def start_cli(tmp_path):
    started = []

    def start(*args, cwd=None, env=None, entry=None) -> subprocess.Popen:
        process = subprocess.Popen(
            **cli_process(tmp_path, args, cwd, env, entry),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        started.append(process)
        return process

    yield start
    for process in started:
        if process.poll() is None:
            # clang-tidy can outlive the process that started it
            if hasattr(os, 'killpg'):
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        process.communicate()
