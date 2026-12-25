"""Tests the whole command against a local fake meeting page. Never connects to Meet."""

import http.server
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import unquote

import pytest
from helpers import DATA, SPEECH

from meet_voice_agent.devices import (
    bot_chrome_pids,
    defaults,
    kill_bot_chrome,
    mic_in_use,
    misrouted,
    our_modules,
)

pytestmark = pytest.mark.chrome


@pytest.fixture
def meeting():
    events = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            wav = self.path.endswith(".wav")
            body = (SPEECH if wav else DATA / "fake_meet.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav" if wav else "text/html")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            events.append(unquote(self.path.removeprefix("/event/")))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://localhost:{server.server_port}", events
    server.shutdown()


def start(url, profile, *args):
    return subprocess.Popen(
        [sys.executable, Path(__file__).parent / "run_fake_meet.py", url, profile, *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,  # so a signal can go to the whole process group, like Ctrl+C
    )


def read_until(proc, text) -> str:
    seen = ""
    for line in proc.stdout:
        seen += line
        if text in line:
            return seen
    raise AssertionError(f"ended without '{text}':\n{seen}")


def assert_clean(before, profile):
    assert our_modules() == [] and bot_chrome_pids(profile) == []
    assert defaults() == before


@pytest.mark.parametrize("path", ["/room", "/ko/room"])  # English and Korean screens
def test_ctrl_c_leaves_and_cleans(meeting, tmp_path, path):
    base, events = meeting
    before = defaults()
    proc = start(f"{base}{path}", tmp_path, "--name", "Tester")
    seen = read_until(proc, "Model session started")
    assert events == ["asked:Tester (AI):mic on, camera off", "entered"]
    assert "Asked to join" in seen
    time.sleep(1)
    os.killpg(proc.pid, signal.SIGINT)
    time.sleep(0.3)
    os.killpg(proc.pid, signal.SIGINT)  # a second press must not stop the cleanup
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 0, out
    assert "Model session closed" in out and "default audio devices: unchanged" in out
    assert events[-1] == "left"
    assert_clean(before, tmp_path)


def test_time_limit(meeting, tmp_path):
    base, events = meeting
    before = defaults()
    proc = start(f"{base}/room", tmp_path, "--max-minutes", "0.03")
    out, _ = proc.communicate(timeout=30)
    assert "Ended: time limit reached" in out and "Model session closed" in out
    assert events[-1] == "left"
    assert_clean(before, tmp_path)


@pytest.mark.parametrize("path", ["/refused", "/ko/refused"])
def test_refused_ends_without_retry(meeting, tmp_path, path):
    base, events = meeting
    before = defaults()
    proc = start(f"{base}{path}", tmp_path)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 1 and "Meet refused to let the bot join" in out
    assert "Connecting to the model" not in out and events == []
    assert_clean(before, tmp_path)


def test_manual_plain_chrome_carries_sound_both_ways(meeting, tmp_path):
    base, events = meeting
    before = defaults()
    proc = start(f"{base}/manual", tmp_path, "--manual")
    seen = read_until(proc, "If someone uninvited joins")
    deadline = time.monotonic() + 15
    while not events and time.monotonic() < deadline:
        time.sleep(0.1)
    assert events == ["entered:false"]  # nothing is automated, so nothing says it is
    commands = [
        Path(f"/proc/{pid}/cmdline").read_text().replace("\0", " ")
        for pid in bot_chrome_pids(tmp_path)
    ]
    for word in ("remote-debugging", "enable-automation", "AutomationControlled"):
        assert not any(word in command for command in commands)
    assert mic_in_use(tmp_path) and misrouted(tmp_path) == [] and defaults() == before
    assert "Connecting to the model" not in seen
    subprocess.run([sys.executable, "-m", "meet_voice_agent.cli", "--start"], check=True)
    out, _ = proc.communicate(timeout=40)
    assert "Model session started" in out and "Model session closed" in out
    assert "end of speech to reply: 1 measured" in out  # the page's sound reached the model
    _, quiet, loud = events[1].split(":")
    assert int(loud) > 150 and int(quiet) < 50  # the model's voice reached the page
    assert "Ended: left the meeting" in out
    assert_clean(before, tmp_path)


def test_manual_window_closed_ends(meeting, tmp_path):
    base, _ = meeting
    before = defaults()
    proc = start(f"{base}/manual", tmp_path, "--manual")
    read_until(proc, "If someone uninvited joins")
    time.sleep(2)
    kill_bot_chrome(tmp_path)
    out, _ = proc.communicate(timeout=20)
    assert "Chrome window was closed" in out and "Connecting to the model" not in out
    assert_clean(before, tmp_path)


def test_human_takes_over_then_removed(meeting, tmp_path):
    base, events = meeting
    before = defaults()
    proc = start(f"{base}/blocked", tmp_path)
    out, _ = proc.communicate(timeout=60)
    assert "ACTION NEEDED" in out and "'Voice Agent (AI)'" in out
    assert "Model session closed" in out and "Ended: left the meeting" in out
    assert events == ["entered"]
    assert_clean(before, tmp_path)


def test_sigkill_then_next_run_cleans(meeting, tmp_path):
    base, _ = meeting
    before = defaults()
    proc = start(f"{base}/room", tmp_path)
    read_until(proc, "Model session started")
    proc.kill()
    proc.wait()
    time.sleep(2)
    orphans = len(bot_chrome_pids(tmp_path))
    try:
        proc = start(f"{base}/room", tmp_path, "--max-minutes", "0.01")
        out, _ = proc.communicate(timeout=30)
    finally:
        kill_bot_chrome(tmp_path)
    assert "Removed 3 devices left by an earlier run" in out, (orphans, out)
    assert "Ended: time limit reached" in out
    assert_clean(before, tmp_path)
