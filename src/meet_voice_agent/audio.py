"""Reading, playing and measuring PCM16 mono audio."""

import array
import asyncio
import math
from collections import deque
from collections.abc import AsyncIterator, Callable

# If the device disappears, stop instead of moving to the real microphone or speakers.
NO_MOVE = "--property=node.dont-reconnect=true"

IN_RATE = 16_000
OUT_RATE = 24_000
CHUNK_MS = 20
IN_CHUNK = IN_RATE * CHUNK_MS // 1000 * 2
OUT_CHUNK = OUT_RATE * CHUNK_MS // 1000 * 2
SILENCE = bytes(OUT_CHUNK)
VOICE_RMS = 300  # About -41 dBFS. Anything louder counts as sound.


def rms(pcm: bytes) -> float:
    samples = array.array("h", pcm)
    return math.sqrt(sum(s * s for s in samples) / len(samples)) if samples else 0.0


def dbfs(level: float) -> float:
    return 20 * math.log10(max(level, 1) / 32768)


async def capture(device: str) -> AsyncIterator[bytes]:
    """Read 20ms chunks from the device. Ends when the device disappears."""
    proc = await asyncio.create_subprocess_exec(
        "parec", f"--device={device}", f"--rate={IN_RATE}", "--channels=1", "--format=s16le",
        "--raw", "--latency-msec=20", NO_MOVE, "--client-name=meet-voice-agent",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )  # fmt: skip
    try:
        while True:
            yield await proc.stdout.readexactly(IN_CHUNK)
    except asyncio.IncompleteReadError:
        return
    finally:
        await _stop(proc)


class Player:
    """Plays to the device without gaps, sending silence when there is nothing to say.

    Audio is handed over in real time, 20ms at a time, so after flush() only the few tens of ms
    already in the device are heard.
    """

    def __init__(self, device: str, on_turn_sound: Callable[[int], None]):
        self.device = device
        self.on_turn_sound = on_turn_sound
        self._queue: deque[tuple[int, bytes]] = deque()
        self._rest = b""
        self._sounded_turn = -1

    def push(self, turn: int, pcm: bytes) -> None:
        pcm = self._rest + pcm
        whole = len(pcm) - len(pcm) % OUT_CHUNK
        for i in range(0, whole, OUT_CHUNK):
            self._queue.append((turn, pcm[i : i + OUT_CHUNK]))
        self._rest = pcm[whole:]

    def end_turn(self, turn: int) -> None:
        if self._rest:
            self._queue.append((turn, self._rest.ljust(OUT_CHUNK, b"\0")))
            self._rest = b""

    def flush(self) -> int:
        """Drop everything waiting to be played and return its length in ms."""
        dropped = len(self._queue) * CHUNK_MS
        self._queue.clear()
        self._rest = b""
        return dropped

    async def run(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            "pacat", "--playback", f"--device={self.device}", f"--rate={OUT_RATE}",
            "--channels=1", "--format=s16le", "--raw", "--latency-msec=40", NO_MOVE,
            "--client-name=meet-voice-agent",
            stdin=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )  # fmt: skip
        loop = asyncio.get_running_loop()
        try:
            proc.stdin.write(SILENCE * 2)
            due = loop.time()
            while True:
                turn, chunk = self._queue.popleft() if self._queue else (-1, SILENCE)
                proc.stdin.write(chunk)
                await proc.stdin.drain()
                if turn > self._sounded_turn and rms(chunk) > VOICE_RMS:
                    self._sounded_turn = turn
                    self.on_turn_sound(turn)
                due += CHUNK_MS / 1000
                if loop.time() - due > 0.2:
                    due = loop.time()
                await asyncio.sleep(max(0.0, due - loop.time()))
        except (BrokenPipeError, ConnectionResetError):
            return
        finally:
            await _stop(proc)


async def _stop(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        proc.kill()
    await proc.wait()
