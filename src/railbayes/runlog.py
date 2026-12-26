"""Copy everything printed during a run into a log file as well."""

import contextlib
import sys
import time
from pathlib import Path


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


@contextlib.contextmanager
def tee_log(path, command=None):
    """Within the block, print to the screen and append to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}" + (f"  {command}" if command else "") + "\n")
        old = sys.stdout
        sys.stdout = _Tee(old, fh)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stdout = old
