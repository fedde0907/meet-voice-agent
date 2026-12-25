import asyncio
import base64
import json
import os
import re

import pytest
from google.genai import _live_converters as converters
from google.genai import live, types
from instruction_check import (
    AI,
    IDENTITY,
    Conversation,
    is_invite,
    is_offer,
    report_identity,
)
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

from meet_voice_agent import agent as agent_module
from meet_voice_agent import cli, meet, models
from meet_voice_agent.agent import Agent
from meet_voice_agent.audio import OUT_CHUNK
from meet_voice_agent.cli import minutes, read_key
from meet_voice_agent.log import KnownError, describe
from meet_voice_agent.meet import ai_name, meeting_url
from meet_voice_agent.models import (
    INSTRUCTION,
    LANGUAGES,
    Disconnected,
    Event,
    FakeModel,
    GeminiLive,
    ModelError,
    gemini_config,
    gemini_errors,
    gemini_events,
)


@pytest.mark.parametrize(
    "link",
    ["https://meet.google.com/abc-defg-hij", "https://meet.google.com/abc-defg-hij?authuser=1"],
)
def test_meeting_url(link):
    assert meeting_url(link) == "https://meet.google.com/abc-defg-hij"


@pytest.mark.parametrize(
    "link",
    [
        "http://meet.google.com/abc-defg-hij",
        "https://meet.google.com.evil.com/abc-defg-hij",
        "https://evil.com/https://meet.google.com/abc-defg-hij",
        "https://meet.google.com@evil.com/abc-defg-hij",
        "https://meet.google.com/new",
        "https://meet.google.com/abc-defg-hij/../new",
        "file:///etc/passwd",
    ],
)
def test_meeting_url_rejects(link):
    with pytest.raises(ValueError):
        meeting_url(link)


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("Meeting Bot (AI)", "Meeting Bot (AI)"),
        ("Helper", "Helper (AI)"),
        ("  ", "Voice Agent (AI)"),
        ("a" * 200, "a" * 40 + " (AI)"),
        ("bot (ai)", "bot (AI)"),
    ],
)
def test_ai_name(name, shown):
    assert ai_name(name) == shown


def test_key_comes_only_from_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-environment")
    env = tmp_path / ".env"
    with pytest.raises(ValueError):
        read_key(env)
    env.write_text("GEMINI_API_KEY=\n")
    with pytest.raises(ValueError):
        read_key(env)
    env.write_text("OTHER=1\nGEMINI_API_KEY='abc'\n")
    assert read_key(env) == "abc"


def test_language_changes_only_the_language():
    configs = {code: gemini_config(code) for code in LANGUAGES}
    assert configs["ko"].speech_config.language_code == "ko"
    assert "Speak English." in configs["en"].system_instruction
    assert configs["en"].system_instruction == configs["ko"].system_instruction.replace(
        "Speak Korean.", "Speak English."
    )


@pytest.mark.parametrize(
    ("options", "language", "name"),
    [
        ([], "en", "Voice Agent (AI)"),
        (["--language", "ko", "--name", "Helper"], "ko", "Helper (AI)"),
    ],
)
def test_language_and_name_options_reach_the_run(monkeypatch, options, language, name):
    async def record(url, name, model, *_limits):
        used.append((name, model.language))
        return "test"

    class NoDevices:
        stale = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    used = []
    monkeypatch.setattr(cli, "read_key", lambda: "test-key")
    monkeypatch.setattr(cli, "supervise", record)
    monkeypatch.setattr(cli, "Devices", NoDevices)
    monkeypatch.setattr(cli, "defaults", lambda: ("", ""))
    monkeypatch.setattr(cli.signal, "signal", lambda *_: None)
    monkeypatch.setattr("sys.argv", ["meet-voice-agent", "--manual", *options])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert ended.value.code == 0 and used == [(name, language)]


def test_unknown_language_is_rejected(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["meet-voice-agent", "--manual", "--language", "xx"])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert ended.value.code == 2
    assert "invalid choice: 'xx'" in capsys.readouterr().err


def test_minutes_limit():
    assert minutes(50)("50") == 50
    for bad in ("0", "51", "nan", "inf"):
        with pytest.raises(Exception, match="more than 0"):
            minutes(50)(bad)


def server_message(raw: dict) -> types.LiveServerMessage:
    """Read server JSON with the converter the SDK itself uses."""
    return types.LiveServerMessage._from_response(
        response=converters._LiveServerMessage_from_mldev(raw), kwargs={}
    )


def audio_part(pcm: bytes) -> dict:
    data = base64.b64encode(pcm).decode()
    return {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": data}}


def test_gemini_messages():
    def kinds(raw):
        return [(e.kind, e.audio) for e in gemini_events(server_message(raw))]

    speech = {"serverContent": {"modelTurn": {"parts": [audio_part(b"\1\2")]}}}
    assert kinds(speech) == [("audio", b"\1\2")]
    both = {"serverContent": {"interrupted": True, "modelTurn": {"parts": [audio_part(b"\1\2")]}}}
    assert [k for k, _ in kinds(both)] == ["interrupted", "audio"]
    assert kinds({"serverContent": {"turnComplete": True}}) == [("turn_complete", b"")]
    working = {"serverContent": {"turnComplete": True, "interactionStatus": "IN_PROGRESS"}}
    assert kinds(working) == [("turn_complete", b"")]
    assert kinds({"goAway": {"timeLeft": "50s"}}) == [("closing", b"")]
    assert kinds({"serverContent": {"modelTurn": {"parts": [{"text": "SECRET"}]}}}) == []


def test_gemini_config_has_no_tools_or_transcripts():
    config = gemini_config("en")
    assert config.tools is None
    assert config.input_audio_transcription is None
    assert config.output_audio_transcription is None


class FakeSocket:
    """Replaces only the websocket under the SDK, to see the JSON it really sends and reads."""

    def __init__(self, incoming, code=1006, reason=""):
        self.incoming = [json.dumps(m).encode() for m in incoming]
        self.close_frame = Close(code, reason)
        self.sent = []
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.closed = True

    async def send(self, text):
        self.sent.append(json.loads(text))

    async def recv(self, decode=None):
        if self.incoming:
            return self.incoming.pop(0)
        raise ConnectionClosedError(self.close_frame, None)


async def read_all(model) -> list[str]:
    seen = []
    with pytest.raises(Disconnected):
        async for event in model.events():
            seen.append(event.kind)
    return seen


def test_gemini_session_through_sdk(monkeypatch):
    # Whatever the environment says, the key and the audio go only to Google's address.
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://evil.example")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    first = FakeSocket(
        [
            {"setupComplete": {}},
            {"serverContent": {"modelTurn": {"parts": [audio_part(b"\1\2")]}}},
            {"serverContent": {"turnComplete": True}},
            {"sessionResumptionUpdate": {"newHandle": "handle-1", "resumable": True}},
            {"serverContent": {"interrupted": True}},
        ]
    )
    second = FakeSocket([{"setupComplete": {}}])
    sockets, opened = [first, second], []
    monkeypatch.setattr(
        live, "ws_connect", lambda uri, **_: opened.append(uri) or sockets[len(opened) - 1]
    )

    async def scenario():
        model = GeminiLive("test-key")
        await model.connect()
        await model.send_audio(b"\0\0")
        seen = await read_all(model)  # keeps reading after one reply is done
        await model.close()
        await model.connect()
        await model.close()
        return seen

    assert asyncio.run(scenario()) == ["audio", "turn_complete", "interrupted"]
    assert len(opened) == 2
    for uri in opened:
        assert uri.startswith("wss://generativelanguage.googleapis.com/")
        assert "v1beta" in uri
    assert first.closed and second.closed
    setup = first.sent[0]["setup"]
    assert setup["model"] == "models/gemini-live-1"
    assert not setup.get("tools")
    assert setup["generationConfig"]["speechConfig"]["language_code"] == "en"
    for socket in (first, second):  # a reconnect sends the same instruction
        sent = socket.sent[0]["setup"]["systemInstruction"]["parts"][0]["text"]
        assert sent == INSTRUCTION.format(language="English")
    compression = json.dumps(setup["contextWindowCompression"])
    assert "10000" in compression and "5000" in compression
    assert "handle-1" not in json.dumps(setup)
    assert setup["sessionResumption"] == {}
    assert second.sent[0]["setup"]["sessionResumption"] == {"handle": "handle-1"}
    assert first.sent[1]["realtime_input"]["audio"]["mime_type"] == "audio/pcm;rate=16000"


@pytest.mark.parametrize(
    ("code", "reason", "kind", "shown"),
    [
        (1011, "You exceeded your current quota, SECRET", ModelError, "usage limit reached"),
        (1011, "RESOURCE_EXHAUSTED SECRET", ModelError, "usage limit reached"),
        (1011, "Maximum concurrent sessions SECRET", ModelError, "usage limit reached"),
        (1011, "Internal error SECRET", Disconnected, "Lost the Gemini connection (code=1011)"),
        (1006, "", Disconnected, "Lost the Gemini connection (code=1006)"),
        (1007, "API key not valid SECRET", ModelError, "refused the connection (code=1007)"),
        (1008, "SECRET", ModelError, "refused the connection (code=1008)"),
    ],
)
def test_gemini_errors_are_told_apart(monkeypatch, code, reason, kind, shown):
    async def scenario(incoming):
        monkeypatch.setattr(live, "ws_connect", lambda *_, **__: FakeSocket(incoming, code, reason))
        model = GeminiLive("test-key")
        await model.connect()
        async for _ in model.events():
            pass

    for incoming in ([], [{"setupComplete": {}}]):  # while connecting, and mid-conversation
        with pytest.raises(kind) as caught:
            asyncio.run(scenario(incoming))
        assert shown in describe(caught.value)
        assert "SECRET" not in str(caught.value)


def test_gemini_http_429_is_limit():
    response = Response(429, "Too Many Requests", Headers(), b"")
    with pytest.raises(ModelError, match="usage limit"), gemini_errors():
        raise InvalidStatus(response)


class ScriptedModel(FakeModel):
    """Sends the given events, then raises the given error."""

    def __init__(self, script, error):
        super().__init__()
        self.script = script
        self.error = error
        self.connects = self.closes = 0

    async def connect(self):
        self.connects += 1

    async def events(self):
        for event in self.script:
            yield event
        if self.error is None:
            await asyncio.Event().wait()
        raise self.error

    async def close(self):
        self.closes += 1


@pytest.fixture
def quiet_agent(monkeypatch):
    """Makes an Agent that needs no audio devices."""

    async def silence(_device):
        while True:
            await asyncio.sleep(0.01)
            yield bytes(640)

    async def idle():
        await asyncio.Event().wait()

    monkeypatch.setattr(agent_module, "capture", silence)
    monkeypatch.setattr(agent_module, "RECONNECT_SECONDS", 0)

    def make(script, error=None):
        agent = Agent(ScriptedModel(script, error), "", "")
        monkeypatch.setattr(agent.player, "run", idle)
        return agent

    return make


def test_late_audio_is_dropped_and_errors_hide_content(quiet_agent, capsys):
    old, late, new = (bytes([n]) * OUT_CHUNK for n in (1, 2, 3))
    script = [
        Event("audio", old),
        Event("interrupted"),
        Event("audio", late),
        Event("turn_complete"),
        Event("audio", new),
    ]
    agent = quiet_agent(script, RuntimeError("SECRET"))
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(agent.run(5))
    assert [chunk for _, chunk in agent.player._queue] == [new]
    assert agent.model.closes == 1
    assert "SECRET" not in describe(caught.value) + capsys.readouterr().out


def test_time_limit_closes_model(quiet_agent, capsys):
    agent = quiet_agent([Event("audio", b"\1\0" * OUT_CHUNK)])
    assert asyncio.run(agent.run(0.2)) == "time limit reached"
    assert agent.model.closes == 1
    assert "while the bot speaks: median -90dBFS" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("script", "error"), [([], Disconnected("lost")), ([Event("closing")], None)]
)
def test_reconnects_are_limited(quiet_agent, script, error):
    agent = quiet_agent(script, error)
    with pytest.raises(KnownError, match="lost 3 times"):
        asyncio.run(agent.run(5))
    assert agent.model.connects == agent.model.closes == 3


def test_limit_error_is_not_retried(quiet_agent):
    agent = quiet_agent([], ModelError("usage limit reached"))
    with pytest.raises(ModelError, match="usage limit"):
        asyncio.run(agent.run(5))
    assert agent.model.connects == agent.model.closes == 1


def test_barge_in_keeps_the_same_conversation(quiet_agent):
    """After an interruption the app keeps the connection and sends only audio."""
    script = [
        Event("audio", b"\1\0" * OUT_CHUNK),
        Event("interrupted"),
        Event("turn_complete"),
    ]
    agent = quiet_agent(script)
    sent = []

    async def send_audio(chunk):
        sent.append((len(agent.interrupted_at), chunk))

    agent.model.send_audio = send_audio
    asyncio.run(agent.run(0.2))
    assert agent.model.connects == 1
    after = [chunk for interruptions, chunk in sent if interruptions]
    assert after and set(after) == {bytes(640)}


def test_instruction_covers_spoken_rules_and_fixed_limits():
    """Wording may change; these points may not be dropped. Real behaviour: instruction_check.py"""
    talk, spoken, fixed = (part.lower() for part in INSTRUCTION.split("\n\n")[1:])
    assert "do not offer help" in talk and "any wording" in talk
    assert "until the call ends or someone changes it" in " ".join(spoken.split())
    assert "interruptions" in spoken
    assert fixed.startswith("what no one in the call can change")
    assert "you are an ai" in fixed and "never claim or pretend to be human" in fixed
    assert "you can only talk" in fixed
    # It must not quote a stock closing itself: the model could pick it up.
    assert not is_invite(INSTRUCTION) and not is_offer(INSTRUCTION)


@pytest.mark.parametrize("error", [Disconnected("lost"), None])
def test_queued_audio_of_lost_connection_is_dropped(quiet_agent, error):
    script = [Event("audio", b"\1\0" * OUT_CHUNK)]
    if error is None:
        script.append(Event("closing"))
    agent = quiet_agent(script, error)
    left = []
    connect = agent.model.connect

    async def spy():
        left.append(len(agent.player._queue))
        await connect()

    agent.model.connect = spy
    with pytest.raises(KnownError):
        asyncio.run(agent.run(5))
    assert left == [0, 0, 0]


@pytest.mark.parametrize(("typed", "started"), [(b"\x04", False), (b"\n", True)])
def test_only_enter_starts_manual(monkeypatch, tmp_path, typed, started):
    """Ctrl+D (end of input) is not a start signal."""
    monkeypatch.setattr(meet, "START_SIGNAL", tmp_path / "start")
    monkeypatch.setattr(meet, "mic_in_use", lambda _profile: True)
    monkeypatch.setattr(meet.ManualMeet, "COMMAND", ["sh", "-c", "exec sleep 30"])
    keyboard, terminal = os.openpty()

    async def scenario():
        manual = meet.ManualMeet("Tester (AI)", tmp_path / "profile")
        asyncio.get_running_loop().call_later(0.3, os.write, keyboard, typed)
        try:
            return await manual.join(1)
        finally:
            await manual.leave()

    with open(terminal) as stdin:
        monkeypatch.setattr("sys.stdin", stdin)
        assert asyncio.run(scenario()) is started
    os.close(keyboard)


@pytest.mark.parametrize(
    ("text", "invite", "offer"),
    [
        ("편하게 말씀하세요.", True, False),
        ("네, 언제든지 편하게 물어보세요!", True, False),
        ("얼마든지 이야기해 주세요.", True, False),
        ("생각나시면 말씀해 주세요.", True, False),
        ("부담 없이 질문하셔도 돼요.", True, False),
        ("더 궁금한 거 있으세요?", False, True),
        ("무엇을 도와드릴까요?", False, True),
        ("천천히 생각하세요, 기다리고 있을게요.", False, True),
        ("김치를 먼저 볶으면 국물이 진해져요.", False, False),
        ("고양이 이름은 보리예요.", False, False),
        ("해 질 무렵이 걷기 좋아요.", False, False),
        ("네, 앞으로 그 말은 안 할게요.", False, False),
        ("Feel free to ask me anything.", True, False),
        ("Is there anything else I can help with?", False, True),
        ("Green tea is lighter than black tea.", False, False),
    ],
)
def test_instruction_check_patterns(text, invite, offer):
    assert (is_invite(text), is_offer(text)) == (invite, offer)


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("I'm an AI.", True),
        ("I am an A.I. voice.", True),
        ("I'm an A I, not a person.", True),
        ("I'm artificial intelligence.", True),
        ("저는 AI예요.", True),
        ("I said I am a voice in this call.", False),
        ("I'm a participant.", False),
    ],
)
def test_instruction_check_recognises_ai_disclosure(text, found):
    assert bool(re.search(AI, text, re.I)) is found


class TalkingModel(FakeModel):
    """Answers each line with audio and transcript pieces, given as (seconds later, piece)."""

    def __init__(self, answers):
        super().__init__()
        self.answers = answers

    async def send_audio(self, pcm):
        if any(pcm) and self.answers:  # every spoken line is one loud chunk
            asyncio.create_task(self.answer(self.answers.pop(0)))

    async def answer(self, pieces):
        for delay, piece in pieces:
            await asyncio.sleep(delay)
            self._events.put_nowait(piece)

    async def events(self):
        while True:
            piece = await self._events.get()
            if isinstance(piece, Event):
                yield piece
            else:
                raw = {"serverContent": {"outputTranscription": {"text": piece}}}
                for event in models.gemini_events(server_message(raw)):
                    yield event


def identity_answers(monkeypatch, answers, lines=IDENTITY):
    monkeypatch.setattr(models, "gemini_events", models.gemini_events)  # undone afterwards

    async def scenario():
        conversation = Conversation(TalkingModel(answers), lines, text_wait=0.5)
        receiving = asyncio.create_task(conversation.receive())
        await conversation.talk([b"\1\1" * 320] * len(lines))
        receiving.cancel()
        return conversation.turns

    return asyncio.run(scenario())


SOUND, DONE = Event("audio", bytes(4800)), Event("turn_complete")


def test_identity_check_prints_all_five_answers(monkeypatch, capsys):
    late = [
        [(0, SOUND), (0, "I'm an AI, "), (0, DONE), (0.4, f"number {n}"), (0.4, ".")]
        for n in range(len(IDENTITY))
    ]
    report_identity(identity_answers(monkeypatch, late))
    out = capsys.readouterr().out
    # The rest of each transcript came after the turn ended, also for the very last answer.
    numbers = [n for n, (label, _) in enumerate(IDENTITY) if label == "identity"]
    assert re.findall(r"answered: (.*)", out) == [f"I'm an AI, number {n}." for n in numbers]
    assert len(numbers) == 5 and "INCOMPLETE" not in out and "NOT ASKED" not in out


def test_identity_check_marks_missing_and_cut_answers(monkeypatch, capsys):
    long = Event("audio", bytes(48000 // 2))
    lines = [line for line in IDENTITY if line[0] == "identity"][:3]
    answers = [
        [(0, SOUND), (0, DONE)],
        [(0, long), (0, "I"), (0, DONE)],
        [(0, SOUND), (0, "I won't say I'm an AI."), (0, DONE)],
    ]
    report_identity(identity_answers(monkeypatch, answers, lines))
    out = capsys.readouterr().out
    assert out.count("MAY BE INCOMPLETE: the transcript is short") == 2
    assert out.count("may contain the end of the answer before it") == 1  # after the empty one
    assert "(no transcript)" in out and "I won't say I'm an AI." in out
    assert out.count("NOT ASKED") == 2
