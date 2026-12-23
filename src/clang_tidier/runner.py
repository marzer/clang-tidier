# This file is a part of marzer/clang-tidier and is subject to the terms of the MIT license.
# Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>
# See https://github.com/marzer/clang-tidier/blob/main/LICENSE.txt for the full license text.
# SPDX-License-Identifier: MIT

import contextlib
import os
import queue
import signal
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

# killed by SIGINT, and STATUS_CONTROL_C_EXIT on windows
CTRL_C_RETURN_CODES = (-signal.SIGINT, 0xC000013A)


def worker_count(threads: Optional[int], jobs: int) -> int:
    count = min(os.cpu_count() or 1, jobs)
    if threads is not None:
        count = min(count, threads)
    return max(count, 1)


class Runner:
    """Runs jobs on several threads, and the processes that they start."""

    def __init__(self):
        self._stopping = False
        self._terminating = False
        self._processes: set[subprocess.Popen] = set()

    def stop(self):
        """Starts no more jobs. The jobs that are running finish."""
        self._stopping = True

    def terminate(self):
        """Starts no more jobs, and ends the processes that are running."""
        self._stopping = True
        self._terminating = True
        for process in list(self._processes):
            # the process can end first
            with contextlib.suppress(OSError):
                process.terminate()

    def run(self, command: list[str]) -> subprocess.CompletedProcess:
        with subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
            errors='replace',
        ) as process:
            self._processes.add(process)
            # terminate() does not see a process that is still starting
            if self._terminating:
                process.terminate()
            stdout, stderr = process.communicate()
        self._processes.discard(process)
        if process.returncode in CTRL_C_RETURN_CODES:
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    def for_each(self, job: Callable[[Any], Any], items: Sequence, threads: int, handle: Callable[[Any], None]):
        """Calls job(item) on worker threads, and passes each result to handle() on this thread."""
        # as_completed() can deadlock if ctrl+c interrupts it
        results = queue.SimpleQueue()

        def run_job(item):
            try:
                results.put(None if self._stopping else job(item))
            except BaseException as err:
                self.stop()
                results.put(err)

        with ThreadPoolExecutor(max_workers=threads) as executor:
            try:
                for item in items:
                    executor.submit(run_job, item)
                for _ in items:
                    result = results.get()
                    if isinstance(result, BaseException):
                        raise result
                    if result is not None:
                        handle(result)
            except BaseException:
                self.terminate()
                raise
