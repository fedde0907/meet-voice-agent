"""Connects the meeting audio to the voice model."""

import asyncio
import time
from statistics import median

from .audio import CHUNK_MS, VOICE_RMS, Player, capture, dbfs, rms
from .log import KnownError, describe, log
from .models import Disconnected, VoiceModel

MAX_CONNECTIONS = 3  # Kept low to save the free tier's 20 requests a day
RECONNECT_SECONDS = 2
NEW_SPEECH_SECONDS = 0.5  # Sound after this much quiet counts as someone starting to speak


class Agent:
    def __init__(self, model: VoiceModel, ear: str, mouth: str):
        self.model = model
        self.ear = ear
        self.player = Player(mouth, self._turn_sound)
        # Both in seconds.
        self.reply_latencies: list[float] = []  # end of speech -> reply handed to the device
        self.stop_latencies: list[float] = []  # start of barge-in -> rest of the reply dropped
        self.interrupted_at: list[float] = []  # time.time()
        self._levels_while_speaking: list[float] = []  # input level while the bot speaks
        self._turn = 0
        self._connected = False
        self._dropping = False
        self._late_bytes = 0
        self._last_voice: float | None = None
        self._voice_started = 0.0
        self._sound_started = 0.0
        self._loudest = 0.0

    async def run(self, max_seconds: float) -> str:
        """Talk until the time limit and return why it ended. The model session is always closed."""
        tasks = [
            asyncio.create_task(self._converse(), name="conversation"),
            asyncio.create_task(self._listen(), name="meeting audio input"),
            asyncio.create_task(self.player.run(), name="voice output"),
            asyncio.create_task(self._report(), name="status report"),
        ]
        try:
            done, _ = await asyncio.wait(
                tasks, timeout=max_seconds, return_when=asyncio.FIRST_COMPLETED
            )
            if not done:
                return "time limit reached"
            task = done.pop()
            task.result()
            raise KnownError(f"The {task.get_name()} stopped unexpectedly.")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._summarize()

    async def _converse(self) -> None:
        """Keep the model connected, with at most MAX_CONNECTIONS connections per run in total."""
        for count in range(1, MAX_CONNECTIONS + 1):
            log(f"Connecting to the model ({count} of at most {MAX_CONNECTIONS} in this run)")
            try:
                async with asyncio.timeout(20):
                    await self.model.connect()
                log("Model session started")
                self._connected = True
                await self._speak()
            except (Disconnected, TimeoutError) as error:
                log(describe(error))
            finally:
                self._connected = False
                await self._close_model()
            # A new connection doesn't know an old reply is playing, so it could not interrupt it.
            if dropped := self.player.flush():
                log(f"Dropped {dropped}ms of queued speech from the lost connection")
            self._end_turn()
            if count < MAX_CONNECTIONS:
                await asyncio.sleep(RECONNECT_SECONDS)
        raise KnownError(f"The model connection was lost {MAX_CONNECTIONS} times. Giving up.")

    async def _close_model(self) -> None:
        try:
            async with asyncio.timeout(5):
                await self.model.close()
            log("Model session closed")
        except Exception as error:
            log(f"Error while closing the model session: {describe(error)}")

    async def _listen(self) -> None:
        async for chunk in capture(self.ear):
            level = rms(chunk)
            self._loudest = max(self._loudest, level)
            if self.player._queue:
                self._levels_while_speaking.append(level)
            if level > VOICE_RMS:
                now = time.monotonic()
                if self._last_voice is None or now - self._last_voice > NEW_SPEECH_SECONDS:
                    self._voice_started = now
                self._last_voice = now
            if self._connected:
                try:
                    await self.model.send_audio(chunk)
                except Disconnected:
                    self._connected = False  # _converse sees the same loss and reconnects

    async def _speak(self) -> None:
        async for event in self.model.events():
            if event.kind == "audio":
                if self._dropping:
                    self._late_bytes += len(event.audio)
                else:
                    self.player.push(self._turn, event.audio)
            elif event.kind == "interrupted":
                # Audio from here until turn_complete is the rest of the interrupted reply.
                dropped = self.player.flush()
                self._dropping = True
                self.interrupted_at.append(time.time())
                if dropped:  # A reply was playing. Speech that began before it counts from there.
                    since = max(self._voice_started, self._sound_started)
                    self.stop_latencies.append(time.monotonic() - since)
                log(f"Interrupted: dropped {dropped}ms of queued speech")
            elif event.kind == "turn_complete":
                self._end_turn()
            elif event.kind == "closing":
                log("The model server says it will close the connection soon.")
                return

    def _end_turn(self) -> None:
        if self._dropping:
            log(f"Interrupted reply finished: dropped {self._late_bytes // 48}ms of late speech")
        else:
            self.player.end_turn(self._turn)
        self._dropping = False
        self._late_bytes = 0
        self._turn += 1

    def _turn_sound(self, _turn: int) -> None:
        self._sound_started = time.monotonic()
        if self._last_voice is not None:
            latency = self._sound_started - self._last_voice
            self.reply_latencies.append(latency)
            log(f"Reply started {latency * 1000:.0f}ms after the end of speech")

    def _summarize(self) -> None:
        """Summarize counts and times only, never what was said."""
        for title, values in (
            ("end of speech to reply", self.reply_latencies),
            ("start of barge-in to silence", self.stop_latencies),
        ):
            if values:
                middle, low, high = (round(f(values) * 1000) for f in (median, min, max))
                times = f"median {middle}ms, min {low}ms, max {high}ms"
                log(f"Summary: {title}: {len(values)} measured, {times}")
            else:
                log(f"Summary: {title}: nothing measured")
        if self._levels_while_speaking:
            levels = self._levels_while_speaking
            voiced = sum(level > VOICE_RMS for level in levels) * 100 // len(levels)
            log(
                f"Summary: input level while the bot speaks: "
                f"median {dbfs(median(levels)):.0f}dBFS, "
                f"max {dbfs(max(levels)):.0f}dBFS, {voiced}% loud enough to be speech"
            )

    async def _report(self) -> None:
        while True:
            await asyncio.sleep(10)
            waiting = len(self.player._queue) * CHUNK_MS
            log(f"Loudest input {dbfs(self._loudest):.0f}dBFS, {waiting}ms waiting to be played")
            self._loudest = 0.0
