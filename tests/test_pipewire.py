"""Tests recorded speech, the fake model and barge-in through real PipeWire virtual devices."""

import asyncio
import os
import signal
import subprocess
import sys
import time

import pytest
from helpers import SPEECH, SPEECH_2, level, read_wav

from meet_voice_agent import devices
from meet_voice_agent.agent import Agent
from meet_voice_agent.audio import CHUNK_MS, IN_RATE, VOICE_RMS, capture, rms
from meet_voice_agent.devices import EAR, MIC, MOUTH, Devices, defaults, our_modules
from meet_voice_agent.log import KnownError
from meet_voice_agent.models import FakeModel

pytestmark = pytest.mark.pipewire


async def say(path) -> float:
    """Play into EAR as if it were the meeting, and return when playback started."""
    await asyncio.create_subprocess_exec("pacat", "--playback", f"--device={EAR}",
        "--rate=16000", "--channels=1", "--format=s16le", "--raw", "--latency-msec=20",
        stdin=path.open("rb"), stderr=subprocess.DEVNULL)  # fmt: skip
    return time.time()


class Recorder:
    """Keeps recorded audio with its arrival times, in memory only."""

    def __init__(self, device):
        self.device = device
        self.chunks: list[tuple[float, bytes]] = []

    async def run(self):
        async for chunk in capture(self.device):
            self.chunks.append((time.time(), chunk))

    def loud(self, hz) -> list[float]:
        return [t for t, c in self.chunks if level(c, hz, IN_RATE) > 1000]

    def peak(self, hz) -> float:
        return max(level(c, hz, IN_RATE) for _, c in self.chunks)


def speech_end(path) -> float:
    """When the last speech in the file ends, in seconds."""
    pcm = read_wav(path)
    size = IN_RATE * CHUNK_MS // 1000 * 2
    voiced = [i for i in range(0, len(pcm), size) if rms(pcm[i : i + size]) > VOICE_RMS]
    return (voiced[-1] + size) / 2 / IN_RATE


def test_conversation_and_interruption(capsys):
    async def scenario():
        heard, mic = Recorder(f"{EAR}.monitor"), Recorder(MIC)
        agent = Agent(FakeModel(answer_seconds=3), f"{EAR}.monitor", MOUTH)
        tasks = [asyncio.create_task(c) for c in (heard.run(), mic.run(), agent.run(60))]
        await asyncio.sleep(0.7)
        started = await say(SPEECH)
        await asyncio.sleep(speech_end(SPEECH) + 0.5 + 0.3 + 1.5)  # in the middle of the reply
        again = await say(SPEECH_2)
        await asyncio.sleep(2.5)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return heard, mic, agent, started, again

    before = defaults()
    with Devices():
        heard, mic, agent, started, again = asyncio.run(scenario())
        assert defaults() == before
    assert defaults() == before and our_modules() == []

    answer = mic.loud(FakeModel.ANSWER_HZ)
    signal_at = agent.interrupted_at[0]
    stop_ms = (max(answer) - signal_at) * 1000
    measured = agent.reply_latencies[0] * 1000
    actual = (min(answer) - started - speech_end(SPEECH)) * 1000
    # While only the bot speaks, the model input must be completely silent.
    quiet_from = max(min(answer) + 0.1, started + len(read_wav(SPEECH)) / 2 / IN_RATE + 0.3)
    alone = [c for t, c in heard.chunks if quiet_from < t < again]
    assert len(alone) > 20
    echo = max(rms(c) for c in alone)
    with capsys.disabled():
        print(f"\n[PipeWire] interruption signal -> microphone silent {stop_ms:.0f}ms")
        print(f"[PipeWire] start of barge-in -> silent {agent.stop_latencies[0] * 1000:.0f}ms")
        print(f"[PipeWire] reply latency: bot {measured:.0f}ms, microphone {actual:.0f}ms")
        print(f"[PipeWire] only the bot speaks: mic {mic.peak(880):.0f}, input RMS {echo:.1f}")
        print(f"[PipeWire] late speech at the microphone {mic.peak(1320):.1f}")
    assert len(agent.interrupted_at) == 1
    assert max(rms(c) for _, c in heard.chunks) > VOICE_RMS
    assert stop_ms < 200
    # The fake model calls 100ms of speech an interruption; the summary has to agree with that.
    # The recording starts with quiet, patchy sound, so the upper limit is generous.
    assert len(agent.stop_latencies) == 1 and 0.08 <= agent.stop_latencies[0] < 0.6
    summary = capsys.readouterr().out
    assert "to reply: 1 measured" in summary and "to silence: 1 measured" in summary
    assert 780 < measured < 1100  # the fake model answers 500 + 300ms after speech
    assert abs(actual - measured) < 200
    assert mic.peak(FakeModel.LATE_HZ) < 300
    assert echo < 5


def test_lost_device_ends_instead_of_moving():
    """If the devices disappear, the run ends instead of moving to the real mic and speakers."""

    async def scenario():
        agent = Agent(FakeModel(), f"{EAR}.monitor", MOUTH)
        run = asyncio.create_task(agent.run(10))
        await asyncio.sleep(1)
        for index in reversed(our_modules()):
            await asyncio.to_thread(devices.pactl, "unload-module", index)
        await asyncio.wait_for(run, 3)

    with Devices(), pytest.raises(KnownError, match="stopped unexpectedly"):
        asyncio.run(scenario())


def test_killed_run_is_cleaned_by_next(tmp_path):
    before = defaults()
    code = (
        "import time; from meet_voice_agent.devices import Devices\n"
        "with Devices(): print('ready', flush=True); time.sleep(60)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    assert proc.stdout.readline() == b"ready\n"
    with pytest.raises(SystemExit):  # two runs at once are not allowed
        Devices().__enter__()
    assert len(our_modules()) == 3
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()
    assert len(our_modules()) == 3
    # Someone else's device with a similar name must survive.
    other = devices.pactl("load-module", "module-null-sink", "sink_name=meetva_ear2")
    try:
        with Devices() as d:
            assert d.stale == 3
        assert our_modules() == []
        assert other in devices.pactl("list", "short", "modules")
    finally:
        devices.pactl("unload-module", other)
    assert defaults() == before
