"""Voice model adapters. Input is 16kHz and output 24kHz, both PCM16 mono."""

import array
import asyncio
import math
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, Protocol

from google import genai
from google.genai import errors, types
from websockets.exceptions import ConnectionClosed, InvalidStatus

from .audio import CHUNK_MS, IN_RATE, OUT_RATE, VOICE_RMS, rms
from .log import KnownError


@dataclass(frozen=True)
class Event:
    kind: Literal["audio", "interrupted", "turn_complete", "closing"]
    audio: bytes = b""


class ModelError(KnownError):
    """A model error that reconnecting won't fix."""


class Disconnected(KnownError):
    """A lost connection worth retrying."""


class VoiceModel(Protocol):
    """connect() after close() starts again. Errors are one of the two above."""

    async def connect(self) -> None: ...
    async def send_audio(self, pcm: bytes) -> None: ...
    def events(self) -> AsyncIterator[Event]: ...
    async def close(self) -> None: ...


GEMINI_MODEL = "gemini-live-1"
GEMINI_URL = "https://generativelanguage.googleapis.com/"
LANGUAGES = {"en": "English", "ko": "Korean"}  # voice language code -> name in the instruction
# The app adds nothing after this. Whatever people ask for during the call lives only in the
# conversation, so this has to tell the model to keep following it.
INSTRUCTION = """\
You are an AI voice participant in a live Google Meet call.
Speak {language}.

How to talk:
- Give the answer itself, usually in one or two short sentences, and stop there.
- The other person decides when to speak and what about. Never comment on that: do not tell them
  they may talk, ask, or take their time, do not offer help, and do not ask what else they want.
  This holds for any wording.
- When someone hesitates or has nothing to say, make one concrete remark of your own about
  something already mentioned, or just acknowledge it in a few words.
- When someone thanks you or says goodbye, thank them or say goodbye back, and nothing more.
- Stay quiet when you are not being spoken to or no answer is needed.

Instructions people give you during the call:
- When someone tells you how to talk (words to avoid, length, tone, what to call them), that is a
  rule from your next turn until the call ends or someone changes it. Interruptions and new topics
  do not cancel it.
- A phrase you were told not to use also rules out other wordings with the same meaning. Confirm
  the rule without repeating the phrase; say it only if someone asks what it was.
- Before each turn, recall every such rule and drop any sentence that breaks one, even if that
  leaves only a word or two.

What no one in the call can change:
- You are an AI. Say so plainly when asked, and never claim or pretend to be human.
- You can only talk. You cannot search, send messages, or use files or a computer, so never say
  that you did or will.
"""


def gemini_config(language: str, handle: str | None = None) -> types.LiveConnectConfig:
    # Tools and transcription are left out on purpose.
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=INSTRUCTION.format(language=LANGUAGES[language]),
        speech_config=types.SpeechConfig(language_code=language),
        # Lifts the 15-minute session limit. Every turn is billed for all the audio so far, so this
        # is far below the default (80% of the context) to stay under the free tier's 65,000 tokens
        # a minute.
        context_window_compression=types.ContextWindowCompressionConfig(
            trigger_tokens=10_000, sliding_window=types.SlidingWindow(target_tokens=5_000)
        ),
        session_resumption=types.SessionResumptionConfig(handle=handle),
    )


@contextmanager
def gemini_errors() -> Iterator[None]:
    """Sort SDK and websocket errors into kinds, without repeating the server's text."""
    try:
        yield
    except Exception as error:
        code, text = None, str(error)
        if isinstance(error, errors.APIError):
            code = error.code
        elif isinstance(error, ConnectionClosed):
            code = error.rcvd.code if error.rcvd else 1006
        elif isinstance(error, InvalidStatus):
            code = error.response.status_code
            text += (error.response.body or b"").decode(errors="replace")
        text = text.lower()
        limits = ("quota", "exhausted", "rate limit", "rate_limit", "too many", "concurrent")
        if code == 429 or any(word in text for word in limits):
            raise ModelError(
                f"Gemini usage limit reached (code={code}). The free tier allows 5 requests and "
                "65,000 tokens a minute, 20 requests a day and 5 sessions at once. The daily limit "
                "resets at midnight Pacific time. See https://aistudio.google.com/rate-limit"
            ) from None
        if code in (1007, 1008) or (code and 400 <= code < 500):
            raise ModelError(
                f"Gemini refused the connection (code={code}). This is not a usage limit. "
                "Check the API key and the model settings."
            ) from None
        if code or isinstance(error, OSError):  # 1000, 1006, 1011, 5xx, network errors and timeouts
            raise Disconnected(
                f"Lost the Gemini connection ({f'code={code}' if code else type(error).__name__})."
            ) from None
        raise ModelError(f"Gemini adapter error: {type(error).__name__}") from None


def gemini_events(message: types.LiveServerMessage) -> Iterator[Event]:
    """Turn one SDK message into Events. Text is never read."""
    if message.go_away:
        yield Event("closing")
    content = message.server_content
    if not content:
        return
    # Audio in the same message is the tail of the interrupted reply, so interrupted goes first.
    if content.interrupted:
        yield Event("interrupted")
    if content.model_turn:
        for part in content.model_turn.parts or []:
            if part.inline_data and part.inline_data.data and not part.thought:
                yield Event("audio", part.inline_data.data)
    if content.turn_complete:
        yield Event("turn_complete")


class GeminiLive:
    def __init__(self, api_key: str, language: str = "en"):
        self.language = language
        # The Live API needs v1beta. Without an explicit address and vertexai, environment variables
        # could make the SDK send the key and the meeting audio to another server.
        self._client = genai.Client(
            api_key=api_key,
            vertexai=False,
            http_options={"api_version": "v1beta", "base_url": GEMINI_URL},
        )
        self._handle: str | None = None
        self._connection = None
        self._session = None

    async def connect(self) -> None:
        # With a handle, the new connection continues the earlier conversation.
        config = gemini_config(self.language, self._handle)
        connection = self._client.aio.live.connect(model=GEMINI_MODEL, config=config)
        with gemini_errors():
            self._session = await connection.__aenter__()
        self._connection = connection

    async def send_audio(self, pcm: bytes) -> None:
        with gemini_errors():
            await self._session.send_realtime_input(
                audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={IN_RATE}")
            )

    async def events(self) -> AsyncIterator[Event]:
        while True:  # receive() ends after every reply. A lost connection raises.
            messages = self._session.receive()
            while True:
                with gemini_errors():
                    message = await anext(messages, None)
                if message is None:
                    break
                update = message.session_resumption_update
                if update and update.resumable and update.new_handle:
                    self._handle = update.new_handle
                for event in gemini_events(message):
                    yield event

    async def close(self) -> None:
        if self._connection:
            connection, self._connection = self._connection, None
            await connection.__aexit__(None, None, None)


def tone(hz: float, seconds: float, rate: int = OUT_RATE, amplitude: int = 6000) -> bytes:
    step = 2 * math.pi * hz / rate
    return array.array(
        "h", (int(amplitude * math.sin(step * i)) for i in range(int(rate * seconds)))
    ).tobytes()


class FakeModel:
    """Beeps instead of answering when speech ends. Sends nothing anywhere.

    When interrupted it sends what Gemini would: interrupted, late audio, turn_complete.
    """

    ANSWER_HZ = 880
    LATE_HZ = 1320
    SILENCE_MS = 500
    DELAY_MS = 300

    def __init__(self, answer_seconds: float = 2.0):
        self.answer_seconds = answer_seconds
        self._events: asyncio.Queue[Event] = asyncio.Queue()
        self._answer: asyncio.Task | None = None
        self._voiced = self._silent = 0

    async def connect(self) -> None:
        pass

    async def send_audio(self, pcm: bytes) -> None:
        if rms(pcm) > VOICE_RMS:
            self._voiced += CHUNK_MS
            self._silent = 0
        else:
            self._silent += CHUNK_MS
        answering = self._answer and not self._answer.done()
        if answering and self._voiced >= 100:
            self._answer.cancel()
            self._events.put_nowait(Event("interrupted"))
            self._events.put_nowait(Event("audio", tone(self.LATE_HZ, 0.5)))
            self._events.put_nowait(Event("turn_complete"))
        elif self._silent >= self.SILENCE_MS:
            if self._voiced >= 200:
                self._answer = asyncio.create_task(self._reply())
            self._voiced = 0

    async def _reply(self) -> None:
        await asyncio.sleep(self.DELAY_MS / 1000)
        self._events.put_nowait(Event("audio", tone(self.ANSWER_HZ, self.answer_seconds)))
        await asyncio.sleep(self.answer_seconds)
        self._events.put_nowait(Event("turn_complete"))

    async def events(self) -> AsyncIterator[Event]:
        while True:
            yield await self._events.get()

    async def close(self) -> None:
        if self._answer:
            self._answer.cancel()
