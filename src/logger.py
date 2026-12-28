"""
logger.py
---------
Drop-in terminal logger. Add two lines to the top of any script:

    from logger import start_logging
    start_logging("results/my_run.txt")

After that, EVERYTHING printed to the terminal (stdout + stderr) is
simultaneously written to the txt file in real time.

The file is flushed after every line, so partial output is not lost
if the job is killed or crashes.
"""

import sys
import os
import datetime


class _Tee:
    """Writes to both a file and the original stream simultaneously."""

    def __init__(self, stream, filepath: str):
        self._stream   = stream
        self._filepath = filepath
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        self._file = open(filepath, "a", encoding="utf-8", buffering=1)

    def write(self, data):
        self._stream.write(data)
        self._stream.flush()
        self._file.write(data)
        self._file.flush()

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def fileno(self):
        # needed for compatibility with some libraries that call fileno()
        return self._stream.fileno()

    def close(self):
        self._file.close()

    # Proxy any other attribute access to the original stream
    def __getattr__(self, name):
        return getattr(self._stream, name)


# Keep references so we can close cleanly
_active_stdout = None
_active_stderr = None


def start_logging(filepath: str, also_stderr: bool = True):
    """
    Start logging all terminal output to `filepath`.

    Args:
        filepath    : path to the output .txt file (created/appended).
        also_stderr : if True, stderr is also captured (default True).
    """
    global _active_stdout, _active_stderr

    # Write a header with timestamp
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 70 + "\n")
        f.write(f"Run started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Command:     {' '.join(sys.argv)}\n")
        f.write("=" * 70 + "\n\n")

    _active_stdout = _Tee(sys.stdout, filepath)
    sys.stdout = _active_stdout

    if also_stderr:
        _active_stderr = _Tee(sys.stderr, filepath)
        sys.stderr = _active_stderr

    print(f"[logger] Terminal output is being saved to: {filepath}")


def stop_logging():
    """Restore original stdout/stderr and close the log file."""
    global _active_stdout, _active_stderr
    if _active_stdout is not None:
        sys.stdout = _active_stdout._stream
        _active_stdout.close()
        _active_stdout = None
    if _active_stderr is not None:
        sys.stderr = _active_stderr._stream
        _active_stderr.close()
        _active_stderr = None
