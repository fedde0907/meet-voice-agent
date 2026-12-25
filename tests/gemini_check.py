"""One real Gemini connection. Run by hand, never by check.sh; it spends free-tier quota.

    uv run python tests/gemini_check.py

No meeting, Chrome or virtual device, and no reconnecting. Audio and text stay in memory; only
times, lengths and the share of Korean letters are printed. The recordings are Korean, so the bot
is set to Korean too. Transcription is switched on for this check only.
"""

import asyncio
import re
import sys
import time

from google.genai import types
from helpers import SPEECH, SPEECH_2, read_wav

from meet_voice_agent import models
from meet_voice_agent.audio import CHUNK_MS, IN_CHUNK, VOICE_RMS, rms
from meet_voice_agent.cli import read_key
from meet_voice_agent.log import describe

app_config = models.gemini_config


def config_with_transcript(*args):
    config = app_config(*args)
    config.output_audio_transcription = types.AudioTranscriptionConfig()
    return config


class Check:
    def __init__(self, model):
        self.model = model
        self.audio: list[tuple[float, int, float]] = []  # time, bytes, level
        self.kinds: list[str] = []
        self.text = ""
        self.turns_done = 0

    async def receive(self):
        """Use the adapter's events() as is, and collect text from the raw messages."""
        original = models.gemini_events

        def spy(message):
            content = message.server_content
            if content and content.output_transcription:
                self.text += content.output_transcription.text or ""
            return original(message)

        models.gemini_events = spy
        async for event in self.model.events():
            if not self.kinds or self.kinds[-1] != event.kind:
                self.kinds.append(event.kind)
            if event.kind == "audio":
                self.audio.append((time.monotonic(), len(event.audio), rms(event.audio)))
            elif event.kind == "turn_complete":
                self.turns_done += 1

    async def send(self, pcm: bytes):
        """Send at real-time speed."""
        due = time.monotonic()
        for i in range(0, len(pcm), IN_CHUNK):
            await self.model.send_audio(pcm[i : i + IN_CHUNK])
            due += CHUNK_MS / 1000
            await asyncio.sleep(max(0.0, due - time.monotonic()))

    async def silence_until(self, done, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not done():
            await self.send(bytes(IN_CHUNK))
        return done()

    def first_sound(self, after: float) -> float | None:
        return next((t for t, _, level in self.audio if t > after and level > 0), None)


def speech(path) -> bytes:
    """Cut the file after the last speech."""
    pcm = read_wav(path)
    voiced = [i for i in range(0, len(pcm), IN_CHUNK) if rms(pcm[i : i + IN_CHUNK]) > VOICE_RMS]
    return pcm[: voiced[-1] + IN_CHUNK]


async def conversation(check: Check) -> None:
    async def one(name: str, path, quiet_first: float) -> None:
        turns = check.turns_done
        await check.send(speech(path))
        ended = time.monotonic()
        if quiet_first:
            await asyncio.sleep(quiet_first)
            early = check.first_sound(ended)
            print(f"{name}: sent nothing for {quiet_first:.0f}s after speech -> reply", end=" ")
            print(f"{(early - ended) * 1000:.0f}ms" if early else "none")
            if early:
                await check.silence_until(lambda: check.turns_done > turns, 20)
                return
        resumed = time.monotonic()
        if await check.silence_until(lambda: check.first_sound(ended) is not None, 10):
            first = check.first_sound(ended)
            print(f"{name}: kept sending silence -> first audio {(first - ended) * 1000:.0f}ms")
            if quiet_first:
                print(f"{name}: counted from the new silence {(first - resumed) * 1000:.0f}ms")
            await check.silence_until(lambda: check.turns_done > turns, 20)
        else:
            print(f"{name}: no reply after 10s of silence")

    await one("first line", SPEECH, 0)
    await one("second line", SPEECH_2, 5)
    if not check.audio:
        await check.model._session.send_realtime_input(text="Hi! Please say a short hello.")
        got = await check.silence_until(lambda: bool(check.audio), 10)
        print(f"spoken reply to text: {'yes' if got else 'no'}")
        await check.silence_until(lambda: check.turns_done > 0, 10)


async def main() -> int:
    models.gemini_config = config_with_transcript
    key = read_key()
    model = models.GeminiLive(key, "ko")
    started = time.monotonic()
    try:
        async with asyncio.timeout(20):
            await model.connect()
    except Exception as error:
        print(f"could not connect: {describe(error)}")
        # No conversation exists yet, so the server's text is safe apart from the key and addresses.
        reason = str(error.__context__ or "").replace(key, "***")
        print("server said:", re.sub(r"\S*(key=|AIza|://)\S*", "***", reason)[:200])
        return 1
    print(f"connected and set up: {(time.monotonic() - started) * 1000:.0f}ms")
    check = Check(model)
    receiving = asyncio.create_task(check.receive())
    talking = asyncio.create_task(conversation(check))
    try:
        async with asyncio.timeout(100):
            await asyncio.wait({receiving, talking}, return_when=asyncio.FIRST_COMPLETED)
        for task in (receiving, talking):
            if task.done():
                task.result()
    except Exception as error:
        print(f"stopped early: {describe(error)}")
        return 1
    finally:
        receiving.cancel()
        talking.cancel()
        await asyncio.gather(receiving, talking, return_exceptions=True)
        await model.close()
        letters = [c for c in check.text if c.isalpha()]
        korean = sum("\uac00" <= c <= "\ud7a3" for c in letters)
        print(f"audio received: {sum(n for _, n, _ in check.audio) / 48000:.1f}s")
        print(f"events in order: {' '.join(check.kinds)}")
        print(f"Korean letters in the replies: {korean}/{len(letters)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
