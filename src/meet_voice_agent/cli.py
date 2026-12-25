import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from playwright.async_api import async_playwright

from .agent import Agent
from .devices import EAR, MOUTH, PROFILE, Devices, defaults, misrouted, our_modules
from .log import KnownError, describe, log
from .meet import DEFAULT_NAME, START_SIGNAL, ManualMeet, Meet, ai_name, meeting_url, open_chrome
from .models import LANGUAGES, FakeModel, GeminiLive

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
MAX_JOIN_MINUTES = 30
MAX_MINUTES = 50  # One connection lasts about 60 minutes, with a warning near 57


def read_key(path: Path = ENV_FILE) -> str:
    """Read GEMINI_API_KEY from .env only. Environment variables are ignored."""
    if path.exists():
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GEMINI_API_KEY" and value.strip().strip("\"'"):
                return value.strip().strip("\"'")
    raise ValueError(f"GEMINI_API_KEY is missing from {path}.")


def minutes(limit: float):
    def parse(text: str) -> float:
        value = float(text)
        if not 0 < value <= limit:
            raise argparse.ArgumentTypeError(f"must be more than 0 and at most {limit}")
        return value

    return parse


async def watch_route() -> None:
    """Return when the bot's Chrome plays to or records from a device that isn't the bot's."""
    while not await asyncio.to_thread(misrouted, PROFILE):
        await asyncio.sleep(1)


async def session(meet, model, max_minutes: float, join_minutes: float) -> str:
    route = asyncio.create_task(watch_route(), name="The bot's Chrome uses another audio device.")
    tasks = [route]
    try:
        join = asyncio.create_task(meet.join(join_minutes * 60))
        tasks.append(join)
        await asyncio.wait({route, join}, return_when=asyncio.FIRST_COMPLETED)
        if route.done():
            route.result()
            raise KnownError(route.get_name())
        if not join.result():
            raise KnownError(f"Could not get into the meeting within {join_minutes:g} minutes.")
        log("Joined the meeting. Starting the conversation.")
        left = asyncio.create_task(meet.wait_until_left(), name="left the meeting")
        talk = asyncio.create_task(Agent(model, f"{EAR}.monitor", MOUTH).run(max_minutes * 60))
        tasks += [left, talk]
        await asyncio.wait({route, left, talk}, return_when=asyncio.FIRST_COMPLETED)
        if talk.done():
            return talk.result()
        if route.done():
            route.result()
            raise KnownError(route.get_name())
        left.result()
        return left.get_name()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            async with asyncio.timeout(10):
                await meet.leave()
        except Exception as error:  # Devices cleans up any Chrome that is left
            log(f"Error while closing Chrome: {describe(error)}")


async def run(url: str | None, name: str, *limits) -> str:
    """With a url the bot asks to join. Without one, a person joins by hand."""
    if url is None:
        return await session(ManualMeet(name, PROFILE), *limits)
    async with async_playwright() as playwright:
        context = await open_chrome(playwright, "https://meet.google.com")
        return await session(Meet(context.pages[0], url, name), *limits)


async def supervise(*args) -> str:
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(
        lambda _, c: log(f"Internal error: {describe(c['exception']) if 'exception' in c else ''}")
    )
    work = asyncio.create_task(run(*args))
    stopping = False

    def stop() -> None:
        nonlocal stopping
        if not stopping:  # A second Ctrl+C must not cut the cleanup short
            stopping = True
            work.cancel()
            log("Stopping: leaving the meeting and removing the devices.")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, stop)
    try:
        return await work
    except asyncio.CancelledError:
        return "stopped by the user"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="meet-voice-agent", description="Join a Google Meet call and talk."
    )
    parser.add_argument("link", nargs="?", help="https://meet.google.com/abc-defg-hij")
    parser.add_argument(
        "--manual", action="store_true", help="open the bot's Chrome and let a person join by hand"
    )
    parser.add_argument(
        "--start", action="store_true", help="tell a waiting --manual run to start talking"
    )
    parser.add_argument(
        "--name", default=DEFAULT_NAME, help="participant name, always ends in (AI)"
    )
    parser.add_argument(
        "--language",
        choices=LANGUAGES,
        default="en",
        help="language the bot speaks: " + ", ".join(f"{k} = {v}" for k, v in LANGUAGES.items()),
    )
    parser.add_argument(
        "--max-minutes",
        type=minutes(MAX_MINUTES),
        default=10,
        help=f"longest conversation (default 10, at most {MAX_MINUTES})",
    )
    parser.add_argument(
        "--join-minutes",
        type=minutes(MAX_JOIN_MINUTES),
        default=5,
        help=f"how long to wait to get in (default 5, at most {MAX_JOIN_MINUTES})",
    )
    parser.add_argument(
        "--model", choices=["gemini", "fake"], default="gemini", help="fake only beeps, for testing"
    )
    args = parser.parse_args()
    if args.start:
        if not our_modules():
            parser.error("no --manual run is waiting")
        START_SIGNAL.touch()
        return
    if args.manual == bool(args.link):
        parser.error("give either a meeting link or --manual")
    try:
        url = None if args.manual else meeting_url(args.link)
        model = GeminiLive(read_key(), args.language) if args.model == "gemini" else FakeModel()
    except ValueError as error:
        parser.error(str(error))
    # The SDK's logs can contain what was said.
    for name in ("google_genai", "websockets", "asyncio"):
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)

    # Clean up even if one of these arrives while the devices are being made.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    before = defaults()
    failed = False
    try:
        with Devices() as devices:
            if devices.stale:
                log(f"Removed {devices.stale} devices left by an earlier run.")
            reason = asyncio.run(
                supervise(url, ai_name(args.name), model, args.max_minutes, args.join_minutes)
            )
            log(f"Ended: {reason}")
    except KeyboardInterrupt:
        log("Ended: stopped by the user")
    except Exception as error:
        failed = True
        log(f"Ended with an error: {describe(error)}")
    same = "unchanged" if defaults() == before else "CHANGED, please check"
    log(f"System default audio devices: {same}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
