import array
import math
import wave
from pathlib import Path

DATA = Path(__file__).parent / "data"
SPEECH = DATA / "zeroth_105_003_0668.wav"
SPEECH_2 = DATA / "zeroth_105_003_0725.wav"


def read_wav(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        return w.readframes(w.getnframes())


def level(pcm: bytes, hz: float, rate: int) -> float:
    """Amplitude of the hz component (Goertzel)."""
    samples = array.array("h", pcm)
    k = 2 * math.cos(2 * math.pi * hz / rate)
    a = b = 0.0
    for s in samples:
        a, b = s + k * a - b, a
    return 2 * math.sqrt(max(a * a + b * b - k * a * b, 0)) / len(samples)
