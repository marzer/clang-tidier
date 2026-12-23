# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import json
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import misk

from . import paths
from .colour import bright
from .utils import find_upwards, warning
from .version import VERSION_STRING

SAVE_INTERVAL = 1.0  # in seconds


def last_modified(files: Iterable[Path]) -> int:
    return max((file.stat().st_mtime_ns for file in files if file.is_file()), default=0)


def make_fingerprint(
    compile_db: Path,
    compile_db_hash: str,
    clang_tidy_version: tuple[int, int, int],
    plugins: list[Path],
    sources: list[Path],
) -> dict[str, Any]:
    """Returns the state that a session depends on. A session restarts if any of the values change."""
    configs = {find_upwards('.clang-tidy', start_dir=dir) for dir in {source.parent for source in sources}}
    return {
        'compilation database': compile_db_hash,
        'clang-tidier version': VERSION_STRING,
        'clang-tidy version': '.'.join(str(v) for v in clang_tidy_version),
        'plugins': [[str(p), last_modified([p])] for p in plugins],
        '.clang-tidy config': last_modified(config for config in configs if config is not None),
        'build scripts': last_modified(compile_db.parent / name for name in ('build.ninja', 'CMakeCache.txt')),
        'clang-tidier script': last_modified(paths.PACKAGE.glob('*.py')),
    }


class Session:
    """The sources that passed in earlier runs over a compilation database."""

    def __init__(self, compile_db: Path, fingerprint: dict[str, Any], sources: list[Path], scratch: Path):
        id = misk.sha1(str(compile_db.resolve()))
        self._file = paths.TEMP / rf'session_{id}.json'
        self._scratch_file = scratch / 'session.json'
        self._fingerprint = fingerprint
        self._modified = {source: source.stat().st_mtime_ns for source in sources}
        self._passed: dict[str, int] = {}  # modification time of each source when it passed

        changed = []
        saved = self._read()
        if 'fingerprint' in saved:
            changed = [name for name in fingerprint if saved['fingerprint'].get(name) != fingerprint[name]]
            if not changed:
                self._passed = saved['passed']

        self.remaining = [source for source in sources if self._passed.get(str(source)) != self._modified[source]]
        if changed:
            self.description = f'Restarting session {bright(id)} (restarted because {changed[0]} changed)'
        elif not self.remaining:
            self.description = f'Restarting session {bright(id)}'
            self.remaining = sources
            self._passed = {}
        elif len(self.remaining) < len(sources):
            self.description = f'Resuming session {bright(id)}'
        else:
            self.description = f'Starting session {bright(id)}'
        self.save()

    def record_passed(self, source: Path):
        """Records a source that passed. Call save() after the last one."""
        self._passed[str(source)] = self._modified[source]
        if time.monotonic() - self._saved_at >= SAVE_INTERVAL:
            self.save()

    def save(self):
        # ctrl+c can interrupt a write
        session = {'fingerprint': self._fingerprint, 'passed': self._passed}
        self._scratch_file.write_text(json.dumps(session, indent='\t'), encoding='utf-8')
        os.replace(self._scratch_file, self._file)
        self._saved_at = time.monotonic()

    def _read(self) -> dict[str, Any]:
        try:
            saved = json.loads(self._file.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            warning('session could not be resumed: could not read session file')
            return {}
        return saved if isinstance(saved, dict) else {}
