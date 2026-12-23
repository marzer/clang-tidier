# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import os
import re
from pathlib import Path

from . import utils
from .colour import bright
from .utils import FatalError, warning


def split_plugin_paths(text: str) -> list[str]:
    parts = re.split(r'[;' + (r'' if utils.IS_WINDOWS else r':') + r']+', str(text))
    parts = [p.strip() for p in parts]
    return [p for p in parts if p]


def resolve_plugin(text: str, origin: str = '') -> Path:
    path = Path(os.path.abspath(text))
    target = path.resolve()
    if not target.is_file():
        link = rf"was symbolic link to {bright(target)} which " if target != path else ''
        raise FatalError(rf"plugin {bright(text)} {origin}{link}did not exist or was not a file")
    return target


def plugins_from_command_line(plugins: list[str]) -> list[Path]:
    return sorted({resolve_plugin(p.strip()) for p in plugins if p.strip()})


def plugins_from_environment() -> list[Path]:
    plugins = set()
    for variable in ('CLANG_TIDY_PLUGINS', 'CLANG_TIDIER_PLUGINS'):
        for text in split_plugin_paths(os.getenv(variable, '')):
            try:
                plugins.add(resolve_plugin(text, origin='(from env) '))
            except FatalError as err:
                warning(f'{err}; it will be ignored')
    return sorted(plugins)
