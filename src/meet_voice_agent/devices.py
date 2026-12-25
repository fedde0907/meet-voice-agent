"""Virtual audio devices used only by the bot.

    Meet audio  -> meetva_ear (sink) -> meetva_ear.monitor -> model input
    model voice -> meetva_mouth (sink) -> meetva_mic (source) -> Meet microphone

The two paths never meet. System defaults and other apps' connections are left alone.
"""

import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from .log import KnownError

EAR = "meetva_ear"
MOUTH = "meetva_mouth"
MIC = "meetva_mic"
DATA_DIR = Path.home() / ".local/share/meet-voice-agent"
PROFILE = DATA_DIR / "chrome-profile"

MODULES = [
    ["module-null-sink", f"sink_name={EAR}", f"sink_properties=device.description={EAR}"],
    ["module-null-sink", f"sink_name={MOUTH}", f"sink_properties=device.description={MOUTH}"],
    [
        "module-remap-source",
        f"master={MOUTH}.monitor",
        f"source_name={MIC}",
        f"source_properties=device.description={MIC}",
    ],
]


def pactl(*args: str) -> str:
    env = {**os.environ, "LC_ALL": "C"}
    done = subprocess.run(
        ["pactl", *args], capture_output=True, text=True, env=env, timeout=10, check=True
    )
    return done.stdout.strip()


def defaults() -> tuple[str, str]:
    return pactl("get-default-sink"), pactl("get-default-source")


def our_modules() -> list[str]:
    """Indexes of the modules this program made. Both the kind and the device name must match."""
    wanted = {(m[0], m[1] if m[0] == "module-null-sink" else m[2]) for m in MODULES}
    found = []
    for line in pactl("list", "short", "modules").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        args = parts[2].split()
        if any(parts[1] == kind and name in args for kind, name in wanted):
            found.append(parts[0])
    return found


def bot_chrome_pids(profile: Path) -> list[int]:
    """Find only the Chrome processes started with the bot's own profile."""
    flag = f"--user-data-dir={profile}"
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            # Chrome sometimes rewrites its title with spaces instead of NULs between arguments.
            args = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if f"{flag} " in f"{args} " and "chrome" in args.split(" ", 1)[0]:
            pids.append(int(entry.name))
    return pids


def kill_bot_chrome(profile: Path) -> bool:
    """Stop any Chrome left on the bot's profile. True if none remain."""
    for sig, wait in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
        for pid in bot_chrome_pids(profile):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if not bot_chrome_pids(profile):
                return True
            time.sleep(0.1)
    return not bot_chrome_pids(profile)


def misrouted(profile: Path) -> list[str]:
    """The bot Chrome's audio streams that are attached to a device that isn't the bot's."""
    pids = {str(pid) for pid in bot_chrome_pids(profile)}
    wrong = []
    for streams, key, devices, expected in (
        ("sink-inputs", "sink", "sinks", EAR),
        ("source-outputs", "source", "sources", MIC),
    ):
        names = {d["index"]: d["name"] for d in json.loads(pactl("-f", "json", "list", devices))}
        for stream in json.loads(pactl("-f", "json", "list", streams)):
            if stream["properties"].get("application.process.id") not in pids:
                continue
            name = names.get(stream[key])
            # A stream that is starting or ending may have no device yet.
            if name is not None and name != expected:
                wrong.append(streams)
    return wrong


def mic_in_use(profile: Path) -> bool:
    """Whether the bot's Chrome is using the microphone."""
    pids = {str(pid) for pid in bot_chrome_pids(profile)}
    outputs = json.loads(pactl("-f", "json", "list", "source-outputs"))
    return any(o["properties"].get("application.process.id") in pids for o in outputs)


class Devices:
    """The devices exist only inside the with block. Only one run at a time."""

    def __init__(self, profile: Path = PROFILE):
        self.profile = profile
        self.stale = 0

    def __enter__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = open(DATA_DIR / "lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise SystemExit("Another meet-voice-agent is already running.") from None
        try:
            # We hold the lock, so anything here now was left by a run that crashed.
            self.stale = self._remove()
            for module in MODULES:
                pactl("load-module", *module)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        previous = [signal.signal(sig, signal.SIG_IGN) for sig in signals]  # finish the cleanup
        try:
            self._remove()
        finally:
            self._lock.close()
            for sig, handler in zip(signals, previous, strict=True):
                signal.signal(sig, handler)

    def _remove(self) -> int:
        # Chrome goes first: without the devices its audio would move to the default speakers.
        if not kill_bot_chrome(self.profile):
            raise KnownError("The bot's Chrome would not stop, so the devices were left in place.")
        modules = our_modules()
        for index in reversed(modules):
            pactl("unload-module", index)
        return len(modules)
