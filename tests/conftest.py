#!/usr/bin/env python3
# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / 'tests' / 'fixtures'


def write_compile_db(directory: Path) -> Path:
    join = subprocess.list2cmdline if os.name == 'nt' else shlex.join
    db = directory / 'compile_commands.json'
    db.write_text(
        json.dumps(
            [
                {
                    'directory': str(directory),
                    'command': join(['c++', '-std=c++17', '-c', str(source), '-o', str(source.with_suffix('.o'))]),
                    'file': str(source),
                }
                for source in sorted(directory.glob('*.cpp'))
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


@pytest.fixture
def project(tmp_path) -> Path:
    directory = tmp_path / 'project'
    shutil.copytree(FIXTURES, directory)
    write_compile_db(directory)
    return directory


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
            **cli_process(tmp_path, args, cwd, env, entry), stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        started.append(process)
        return process

    yield start
    for process in started:
        if process.poll() is None:
            process.kill()
        process.communicate()
