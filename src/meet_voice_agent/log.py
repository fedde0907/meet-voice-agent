"""Logs only states, times, lengths and levels.

Exception messages can contain model output or the meeting link, so only type and place are shown.
"""

import time
import traceback


class KnownError(Exception):
    """An error whose message we wrote ourselves, so it is safe to show."""


def log(message: str) -> None:
    try:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
    except OSError:
        pass  # Keep cleaning up even if the terminal has gone


def describe(exc: BaseException) -> str:
    if isinstance(exc, KnownError):
        return str(exc)
    where = ""
    frames = traceback.extract_tb(exc.__traceback__)
    if frames:
        where = f" ({frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].lineno})"
    code = getattr(exc, "code", None)
    return f"{type(exc).__name__}{f' code={code}' if isinstance(code, int) else ''}{where}"
