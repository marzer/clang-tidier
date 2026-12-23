# Contributing to clang-tidier

Firstly: thanks! Any help is greatly appreciated.

For most situations the easiest way for you to contribute is to simply let me know what's going on by
[reporting an issue or requesting a feature][issues].

If you'd like to contribute more directly via a pull request, see below.

- [Pull Requests](#pull-requests)
	- [Getting started](#getting-started)
	- [Running the tests](#running-the-tests)
	- [Code style](#code-style)
	- [Versioning and releases](#versioning-and-releases)

## Pull Requests

### Getting started

Install clang-tidier as 'editable' from a clone of the repository, then enable the pre-commit hooks:

```sh
git clone <your clang-tidier fork>
cd clang-tidier
pip install -e '.[dev]'
pre-commit install
```

The `[dev]` extra pulls in pytest, ruff, pyright and pre-commit, at the versions CI uses.

### Running the tests

```sh
pytest
```

There are two kinds of test.

The unit tests in [tests/test_units.py] cover the pure helper functions. They need nothing beyond Python and run in
well under a second.

The CLI tests in [tests/test_cli.py] run clang-tidier in a subprocess. Most of them work on a copy of tests/fixtures in
a temporary directory, so `--fix` can't touch the repository. They need clang-tidy on your PATH, either as `clang-tidy`
or as a versioned `clang-tidy-N`. Some tests also need git. A test is skipped when clang-tidy or git is missing. Tests
that replace clang-tidy with a shell script are skipped on Windows.

Some tests configure tests/test_project or tests/test_pch_project with cmake, so they need cmake, a C++ compiler, and
make or Ninja. They are skipped when cmake is missing. On Windows they are also skipped unless CMAKE_GENERATOR is set to
a Ninja or Makefile generator; to run them there, set CMAKE_GENERATOR to Ninja in a developer prompt. The
tests/test_pch_project tests run once with g++ and once with clang++, and skip a compiler that is not on PATH. Otherwise
a missing compiler or build tool makes them fail.

CI runs the whole suite on Python 3.9 to 3.14 on Linux, and on Python 3.14 on Windows and macOS. These jobs use the
clang-tidy in the runner image. Two more Linux jobs use clang-tidy 14 and 20. The cmake tests are skipped on Windows.

The checks in the .clang-tidy files under tests behave the same way in all of those versions. The test sources include
no standard headers, so the results don't depend on the toolchain. Keep both true when adding fixtures.

### Code style

It's Python. I'm primarily a C++ programmer. I really don't care that much.

The codebase is linted and formatted with [ruff], and type-checked with [pyright]. The config for both is in
pyproject.toml. The pre-commit hooks run ruff on every commit, and CI runs the same hooks plus pyright. To run them by
hand:

```sh
pre-commit run --all-files
pyright
```

I'm not too fussy though. I'm unlikely to reject a PR on the basis of style unless you do something truly horrendous.

### Versioning and releases

The version is stored in one place: the VERSION file at the repo root, a bare major.minor.patch triplet. setuptools
reads it at build time. At runtime clang-tidier reads the same file, or the installed package metadata when it runs
from a wheel.

Releases are automated and maintainer-only. Bumping VERSION on main cuts a release: CI tags `v<version>`, and that tag
triggers the publish workflow that uploads to PyPI.

The practical upshot for a PR: **don't touch VERSION**. I bump it myself when cutting a release, so a PR that also bumps
it just invites a merge conflict or an accidental publish. User-visible changes go under the Unreleased heading at the
top of CHANGELOG.md; I rename that heading when I bump the version.

<br /><br />

[issues]: https://github.com/marzer/clang-tidier/issues
[ruff]: https://docs.astral.sh/ruff/
[pyright]: https://microsoft.github.io/pyright/
[tests/test_units.py]: https://github.com/marzer/clang-tidier/blob/main/tests/test_units.py
[tests/test_cli.py]: https://github.com/marzer/clang-tidier/blob/main/tests/test_cli.py
