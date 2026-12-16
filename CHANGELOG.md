# Changelog

## v0.13.0 - 2026-12-17

- added `--gitignore`, `--no-gitignore`
- fixed sources in a directory that git ignores being checked
- fixed concurrent runs over one compilation database deleting each other's working copy of it
- fixed findings in headers reached through a CMake precompiled header being suppressed
- fixed a CMake precompiled header at a path containing a space not being dropped
- fixed `--no-session` deleting the saved session for its compilation database
- fixed `--fix` corrupting headers shared between sources (when `clang-apply-replacements` is available)
- fixed `--fix` counting a file as clean when one of its warnings had no fix
- fixed clang-tidy 19.1.0 to 20.1.2 ignoring the header filters set in `.clang-tidy`
- fixed output from files checked in parallel being interleaved

## v0.12.0 - 2026-10-15

- fixed clang-tidier failing on Windows, macOS and Python 3.14, where worker processes are not forked
- fixed `--labels-only` dropping the first label of each file, so a file with one warning printed nothing
- fixed clang-tidy's output being post-processed twice when it wrote to both stdout and stderr
- fixed a worker process crash being reported twice
- fixed a crash when the session file was deleted or emptied during a run
- fixed a crash when the CPU count could not be determined
- fixed the error for a non-array compilation database naming `clang-tidy` instead of `compile_commands.json`
- fixed compilation database discovery picking an arbitrary subdirectory when several had one
- fixed `.gitignore` rules being ignored in git worktrees and other checkouts where `.git` is a file
- dropped support for Python 3.8

## v0.11.2 - 2026-02-26

- Fixed various minor issues introduced by clang-tidy 22

## v0.11.1 - 2025-10-22

- Fixed f-string `SyntaxError` exception on some python versions

## v0.11.0 - 2025-10-21

- Added `--pch`, `--no-pch`

## v0.10.2 - 2025-10-21

- Fixed `--allow-no-checks` being passed to `clang-tidy` < 19.0
- Fixed plugin information being emitted in `--labels-only` mode
- Fixed minor output formatting issues

## v0.10.1 - 2025-04-12

- Fixed all errors being disabled being treated as an error

## v0.10.0 - 2025-04-04

- Added `--external`, `--no-external`

## v0.9.1 - 2025-03-20

- Fixed issues with plugin symlink resolution

## v0.9.0 - 2025-03-19

- Added support for reading plugins from environment
- Added diagnostics if a specified plugin does not exist
- Fixed plugin changes not trigging session restarts in some circumstances

## v0.8.0 - 2025-03-16

- Added `--plugins`

## v0.7.2 - 2025-03-11

- Fixed some additional compiler flag-related breakages

## v0.7.1 - 2025-02-26

- Fixed some additional compiler flag-related breakages

## v0.7.0 - 2025-02-12

- Added `--fix`
- Fixed clang's `-ftime-trace` causing failures in some cases

## v0.6.0 - 2025-02-10

- Added `--relative-paths` to enable relative paths in output
- Fixed paths in output always being relative by default

## v0.5.2 - 2025-01-30

- Fixed compiler argument slicing regression introduced in v0.5.1

## v0.5.1 - 2025-01-29

- Fixed sanitizer and GCC flags breaking clang-tidy in some common cases

## v0.5.0 - 2025-01-27

- Added `--batch x/y` to enable distributed parallelism
- Minor internal fixes

## v0.4.1 - 2024-11-19

- Fixed precompiled headers breaking runs in some circumstances
- Improved wording of session restart message

## v0.4.0 - 2024-09-07

- Fixed sessions not restarting if `.clang-tidy` is modified
- Added `--labels-only`
- Minor performance improvements

## v0.3.0 - 2024-08-04

- Added `--no-session`
- Added use of sessions by default

## v0.2.0 - 2024-08-03

- Added `--session`

## v0.1.2 - 2024-06-06

- Fixed build-generated translation causing 'did not exist or was not a file' errors
- Improved performance of TU enumeration step

## v0.1.1 - 2024-05-16

- Fixed issues with older clang-tidy versions trying to use `--use-color`

## v0.1.0 - 2024-05-09

- First public release 🎉
