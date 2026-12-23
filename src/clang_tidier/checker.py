# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import misk

from .clang_tidy import (
    ClangTidy,
    clean_clang_tidy_output,
    header_filter_args,
    make_clang_tidy_command,
    misreads_header_filters,
)
from .colour import bright
from .fixes import applied_every_fix, drop_note_fixes, every_diagnostic_has_a_fix, has_truncated_fix
from .runner import Runner
from .utils import normalize_path


def has_finding(output: str) -> bool:
    return re.search(r'(?:[Ww]arning|[Ee]rror|WARNING|ERROR):', output) is not None


def format_labels(output: str) -> str:
    labels = set()
    for line in output.splitlines():
        if re.match(r'\s|(?:.+?: )?note:', line):
            continue
        m = re.fullmatch(r'(?:.+?: )?(?:warning|error): .+ \[([a-zA-Z0-9.,-]+)\]', line)
        if m:
            labels.update(rf'[{label}]' for label in m[1].split(','))
        elif has_finding(line):
            labels.add(line)
    return '\n'.join(sorted(labels))


def with_relative_paths(output: str, src_file: Path) -> str:
    def relative(m: re.Match) -> str:
        path = Path(m[0])
        # format_problems() highlights the path of the source
        if path == src_file or not path.is_absolute():
            return m[0]
        return str(normalize_path(path, relative=True))

    return re.sub(r'^\S.*?(?=:[0-9]+:[0-9]+: (?:warning|error|note): )', relative, output, flags=re.MULTILINE)


def format_problems(
    src_file: Path,
    stdout: str,
    stderr: str,
    returncode: int = 0,
    labels_only: bool = False,
    werror: bool = False,
    relative_paths: bool = False,
) -> str:
    msg = ''
    if labels_only:
        msg = format_labels(f'{stdout}\n{stderr}')
    else:
        both_have_content = bool(stdout and stderr)
        indent = "    " if both_have_content else ""
        for name, content in (('stdout', stdout), ('stderr', stderr)):
            if both_have_content:
                msg += f"\n  {name}:"
            if relative_paths:
                content = with_relative_paths(content, src_file)
            for line in content.splitlines():
                if line.strip():
                    msg += f"\n{indent}{line}"

    leading_newline = False
    if msg and not labels_only:
        msg = re.sub(
            r'^(.+?): warning: (.+?) (\[[a-zA-Z0-9.,-]+\])$',
            lambda m: rf'{m[1]}: {"error" if werror else "warning"}: {m[2]} {bright(m[3])}',
            msg,
            flags=re.MULTILINE,
        )
        msg = msg.replace(': error:', r': ' + bright('error:', colour='RED'))
        msg = msg.replace(': warning:', r': ' + bright('warning:', colour='YELLOW'))
        msg = msg.replace(': note:', r': ' + bright('note:', colour='CYAN'))
        path = bright(normalize_path(src_file, relative=relative_paths))
        msg = f'Problems found in {path}:{msg.replace(str(src_file), path)}'
        leading_newline = True
    if returncode != 0:
        msg += f"\nclang-tidy subprocess exited with code {returncode}."
    msg = msg.strip()
    return f'\n{msg}' if leading_newline else msg


@dataclass(frozen=True)
class Report:
    source: Path
    text: str
    has_problems: bool
    clang_tidy_failed: bool
    fixes_pending: bool

    @property
    def passed(self) -> bool:
        return not (self.has_problems or self.clang_tidy_failed or self.fixes_pending)


@dataclass(frozen=True)
class Checker:
    runner: Runner
    clang_tidy: ClangTidy
    compile_db: Path
    plugins: list[Path]
    fix: bool
    export_directory: Optional[Path]  # None if clang-tidy applies the fixes
    werror: bool
    labels_only: bool
    relative_paths: bool

    def check(self, source: Path) -> Report:
        exported = None
        if self.export_directory is not None:
            # clang-apply-replacements reads every .yaml, and some exported fixes are unsafe
            exported = self.export_directory / f'{misk.sha1(str(source))}.part'

        result = self.runner.run(
            make_clang_tidy_command(
                self.clang_tidy.exe,
                self.clang_tidy.version,
                self.compile_db,
                source,
                self.fix and exported is None,
                self.plugins,
                exported,
                self._header_filters(source),
            )
        )
        stdout = clean_clang_tidy_output(result.stdout)
        stderr = clean_clang_tidy_output(result.stderr)
        failed = result.returncode != 0
        path = bright(normalize_path(source, relative=self.relative_paths))

        text = ''
        fixes = None
        # --fix applies nothing to a translation unit that failed to compile
        if exported is not None and exported.exists() and not failed:
            fixes = drop_note_fixes(exported.read_text(encoding='utf-8'))
            if has_truncated_fix(fixes):
                fixes = None
                if not self.labels_only:
                    text = f"{bright('warning:', 'yellow')} the fixes for {path} were not applied: one contains text that is not UTF-8\n"
            else:
                exported.with_suffix('.yaml').write_text(fixes, encoding='utf-8')

        fixed = False
        if self.fix and not failed and not has_finding(stderr):
            fixed = applied_every_fix(stderr) if exported is None else bool(fixes and every_diagnostic_has_a_fix(fixes))
        has_problems = has_finding(stderr) or (has_finding(stdout) and not fixed)

        if has_problems or failed:
            if self.werror:
                self.runner.stop()
            text += format_problems(
                source, stdout, stderr, result.returncode, self.labels_only, self.werror, self.relative_paths
            )
        elif not self.labels_only:
            text += f'No problems found in {path}.'
        return Report(source, text, has_problems, failed, fixes_pending=fixes is not None)

    def _header_filters(self, source: Path) -> list[str]:
        if not misreads_header_filters(self.clang_tidy.version):
            return []
        config = self.runner.run([self.clang_tidy.exe, rf'-p={self.compile_db.parent}', '--dump-config', str(source)])
        return header_filter_args(config.stdout) if config.returncode == 0 else []
