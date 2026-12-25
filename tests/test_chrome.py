"""Tests page sound and microphone in real Chrome with the bot's settings. Never opens Meet."""

import asyncio
import functools
import http.server
import threading

import pytest
from helpers import DATA, SPEECH, SPEECH_2, read_wav
from playwright.async_api import async_playwright
from test_pipewire import Recorder, speech_end

from meet_voice_agent import devices
from meet_voice_agent.agent import Agent
from meet_voice_agent.audio import IN_RATE, VOICE_RMS, rms
from meet_voice_agent.devices import (
    EAR,
    MOUTH,
    Devices,
    bot_chrome_pids,
    defaults,
    misrouted,
    our_modules,
)
from meet_voice_agent.meet import open_chrome
from meet_voice_agent.models import FakeModel

pytestmark = pytest.mark.chrome


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def test_page_and_model_hear_each_other(tmp_path, capsys, monkeypatch):
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=DATA)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    origin = f"http://localhost:{server.server_port}"

    async def scenario():
        heard = Recorder(f"{EAR}.monitor")
        agent = Agent(FakeModel(answer_seconds=3), f"{EAR}.monitor", MOUTH)
        async with async_playwright() as playwright:
            context = await open_chrome(playwright, origin, tmp_path)
            page = context.pages[0]
            await page.goto(f"{origin}/page.html")
            await page.click("#start")
            await page.wait_for_function("window.ready")
            tasks = [asyncio.create_task(heard.run()), asyncio.create_task(agent.run(60))]
            await asyncio.sleep(0.5)
            started = await page.evaluate(f"play('{SPEECH.name}')")
            assert misrouted(tmp_path) == [] and bot_chrome_pids(tmp_path)
            await asyncio.sleep(speech_end(SPEECH) + 0.5 + 0.3 + 1.5)
            again = await page.evaluate(f"play('{SPEECH_2.name}')")
            await asyncio.sleep(2.0)
            samples = await page.evaluate("samples")
            camera = await page.evaluate(
                "navigator.permissions.query({name: 'camera'}).then(p => p.state)"
            )
            automated = await page.evaluate("navigator.webdriver")
            # Expecting other devices must make every current stream count as misrouted.
            with monkeypatch.context() as patch:
                patch.setattr(devices, "EAR", "elsewhere")
                patch.setattr(devices, "MIC", "elsewhere")
                assert {"sink-inputs", "source-outputs"} == set(misrouted(tmp_path))
            for task in tasks:
                task.cancel()
            # Chrome's audio must not move to another device when ours disappear.
            for index in reversed(our_modules()):
                devices.pactl("unload-module", index)
            await asyncio.sleep(0.5)
            assert misrouted(tmp_path) == []
            await asyncio.gather(*tasks, return_exceptions=True)
            await context.close()
        return heard, agent, started, again, samples, camera, automated

    before = defaults()
    with Devices(tmp_path):
        heard, agent, started, again, samples, camera, automated = asyncio.run(scenario())
        assert defaults() == before
    server.shutdown()
    assert defaults() == before and our_modules() == [] and not bot_chrome_pids(tmp_path)

    answer = [t for t, a, _ in samples if a > 1000]
    stop_ms = (max(answer) - agent.interrupted_at[0]) * 1000
    measured = agent.reply_latencies[0] * 1000
    actual = (min(answer) - started - speech_end(SPEECH)) * 1000
    late = max(b for _, _, b in samples)
    quiet_from = max(min(answer) + 0.1, started + len(read_wav(SPEECH)) / 2 / IN_RATE + 0.3)
    alone = [rms(c) for t, c in heard.chunks if quiet_from < t < again]
    page_level = max(rms(c) for t, c in heard.chunks if t < min(answer))
    with capsys.disabled():
        print(f"\n[Chrome] page sound -> model input, loudest RMS {page_level:.0f}")
        print(f"[Chrome] model voice -> page microphone, 880Hz {max(a for _, a, _ in samples):.0f}")
        print(f"[Chrome] model input RMS while only the bot speaks {max(alone):.1f} ({len(alone)})")
        print(f"[Chrome] interruption signal -> page microphone silent {stop_ms:.0f}ms")
        print(f"[Chrome] reply latency: bot {measured:.0f}ms, page {actual:.0f}ms")
        print(f"[Chrome] late speech, 1320Hz {late:.1f}")
    assert page_level > VOICE_RMS
    assert len(alone) > 20 and max(alone) < 5
    assert len(agent.interrupted_at) == 1 and stop_ms < 300
    assert 780 < measured < 1100 and abs(actual - measured) < 300
    assert late < 300
    assert camera == "denied"
    assert automated is True  # automation is not hidden
