"""Joins Meet as a guest in a Chrome used only by the bot.

Automation is never hidden. The bot asks to join once; after that a person takes over.
Buttons are looked up by their English and Korean names, because Meet may show either.
"""

import asyncio
import os
import re
import sys
from pathlib import Path

from playwright.async_api import BrowserContext, Page, Playwright
from playwright.async_api import Error as PlaywrightError

from .devices import DATA_DIR, EAR, MIC, PROFILE, mic_in_use
from .log import KnownError, log

JOIN = re.compile(r"참여 요청|지금 참여|참여하기|Ask to join|Join now", re.I)
LEAVE = re.compile(r"통화에서 나가기|Leave call", re.I)
PEOPLE = re.compile(r"참여자|사용자 표시|모든 사용자|^People|Show everyone|participants", re.I)
REFUSED = re.compile(r"참여할 수 없습니다|You can['’]t join this", re.I)
MIC_ON = re.compile(r"마이크 켜기|Turn on microphone", re.I)
CAMERA_OFF = re.compile(r"카메라 끄기|Turn off camera", re.I)


DEFAULT_NAME = "Voice Agent (AI)"
START_SIGNAL = DATA_DIR / "start"  # Tells a --manual run that the person has joined


def meeting_url(link: str) -> str:
    """Accept only meet.google.com meeting links and keep nothing but the meeting code."""
    match = re.fullmatch(
        r"https://meet\.google\.com/([a-z]{3}-[a-z]{4}-[a-z]{3})/?(?:[?#]\S*)?", link.strip()
    )
    if not match:
        raise ValueError("The meeting link must look like https://meet.google.com/abc-defg-hij")
    return f"https://meet.google.com/{match[1]}"


def ai_name(name: str) -> str:
    """Make sure the name visibly ends with (AI)."""
    name = "".join(c for c in name if c.isprintable())
    base = re.sub(r"(\s*\(AI\))+\s*$", "", name, flags=re.I).strip()[:40].strip()
    return f"{base} (AI)" if base else DEFAULT_NAME


def chrome_env() -> dict[str, str]:
    """Route audio through the bot's devices only, never to the real speakers if they vanish."""
    return {
        **os.environ,
        "PULSE_SINK": EAR,
        "PULSE_SOURCE": MIC,
        "PULSE_PROP": "node.dont-reconnect=true",
    }


async def open_chrome(playwright: Playwright, origin: str, profile: Path = PROFILE):
    """Chrome that allows only the microphone, and only for origin. The camera is never allowed."""
    profile.mkdir(parents=True, exist_ok=True, mode=0o700)
    context: BrowserContext = await playwright.chromium.launch_persistent_context(
        profile,
        channel="chrome",
        headless=False,
        chromium_sandbox=True,
        env=chrome_env(),
        handle_sigint=False,
        handle_sigterm=False,
        handle_sighup=False,
        locale="en-US",
        no_viewport=True,
    )
    await context.grant_permissions(["microphone"], origin=origin)
    return context


class Meet:
    def __init__(self, page: Page, url: str, name: str):
        self.page = page
        self.url = url
        self.name = name

    async def _visible(self, pattern: re.Pattern) -> bool:
        return await self.page.get_by_role("button", name=pattern).first.is_visible()

    async def in_call(self) -> bool:
        # The waiting screen may have a leave button too, so also look for the people button.
        return (
            self.page.url.startswith(self.url)
            and await self._visible(LEAVE)
            and await self._visible(PEOPLE)
        )

    async def join(self, timeout: float) -> bool:
        """Ask to join once, then wait until the bot is in, let in by itself or by a person."""
        log("Opening the meeting page")
        await self.page.goto(self.url, wait_until="domcontentloaded")
        loop = asyncio.get_running_loop()
        started = loop.time()
        asked = told = False
        while loop.time() - started < timeout:
            if await self.in_call():
                return True
            if await self.page.get_by_role("heading", name=REFUSED).first.is_visible():
                raise KnownError(
                    "Meet refused to let the bot join. It will not ask again. Check the meeting's "
                    "access settings, or join by hand with --manual."
                )
            if not asked and not told:
                asked = await self._ask()
                if asked:
                    log("Asked to join. Someone in the meeting needs to let the bot in.")
            waited = loop.time() - started
            if not told and (waited > 60 if asked else waited > 20):
                told = True
                self._tell_human(asked)
            await asyncio.sleep(0.5)
        return False

    async def _ask(self) -> bool:
        """Fill in the name and press the ask button. False if the page isn't ready yet."""
        name_box = self.page.get_by_role("textbox").first
        button = self.page.get_by_role("button", name=JOIN).first
        if not (await name_box.is_visible() and await button.is_visible()):
            return False
        try:
            await name_box.fill(self.name, timeout=3000)
            for pattern in (MIC_ON, CAMERA_OFF):
                if await self._visible(pattern):
                    toggle = self.page.get_by_role("button", name=pattern).first
                    await toggle.click(timeout=3000)
        except PlaywrightError:
            return False
        try:
            await button.click(timeout=3000)
        except PlaywrightError:
            pass  # It may have been pressed. Don't press again, so we never ask twice.
        return True

    def _tell_human(self, asked: bool) -> None:
        log("=" * 60)
        if asked:
            log("ACTION NEEDED: the bot is not in the meeting yet.")
            log("Let it in from the meeting, or check what the bot's Chrome window says.")
        else:
            log("ACTION NEEDED: the bot could not get through the guest screen.")
            log("Please join the meeting yourself in the bot's Chrome window.")
        log(f"Use exactly '{self.name}' as the name. Microphone on, camera off.")
        log("The bot continues once you are in and will not ask again. Ctrl+C to stop.")
        log("=" * 60)

    async def wait_until_left(self) -> None:
        """Left means no leave button for 3 seconds. A button that is only hidden still counts."""
        button = self.page.get_by_role("button", name=LEAVE, include_hidden=True)
        missing = 0
        while missing < 3:
            try:
                here = self.page.url.startswith(self.url) and await button.count()
                missing = 0 if here else missing + 1
            except PlaywrightError:
                return  # The window or tab was closed
            await asyncio.sleep(1)

    async def leave(self) -> None:
        try:
            await self.page.get_by_role("button", name=LEAVE).first.click(timeout=2000)
            await asyncio.sleep(1)  # Time for the server to hear that we left
        except PlaywrightError:
            pass  # Already out, or the window is closed. Closing Chrome also leaves the meeting.
        await self.page.context.close()


class ManualMeet:
    """An ordinary Chrome where a person joins by hand. The program never reads or controls it.

    No automation is attached; only the bot's profile and audio devices are set.
    """

    # Stay out of the system keyring. Any sign-in is kept only in the bot's profile folder.
    COMMAND = ["google-chrome-stable", "--no-first-run", "--no-default-browser-check",
               "--password-store=basic"]  # fmt: skip
    START_PAGE = "about:blank"

    def __init__(self, name: str, profile: Path = PROFILE):
        self.name = name
        self.profile = profile
        self.chrome: asyncio.subprocess.Process | None = None

    async def join(self, timeout: float) -> bool:
        """Open the window and wait until the person has joined and gives the start signal."""
        self.profile.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.chrome = await asyncio.create_subprocess_exec(
            *self.COMMAND, f"--user-data-dir={self.profile}", self.START_PAGE,
            env=chrome_env(), stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )  # fmt: skip
        log("Opened the bot's Chrome window. What to do:")
        log("1. Enter the meeting link in the address bar and allow the microphone if asked.")
        log(f"2. Join with the name '{self.name}', microphone on, camera off.")
        log("3. Once everyone agrees to an AI joining and to sending audio, press Enter here.")
        log("   Or run this in another terminal: uv run meet-voice-agent --start")
        log("Nothing is sent to the model before the start signal.")
        log("The bot can't tell who is in the call. If someone uninvited joins, close the window.")
        loop = asyncio.get_running_loop()
        until = loop.time() + timeout
        START_SIGNAL.unlink(missing_ok=True)

        def typed() -> None:
            if sys.stdin.readline().endswith("\n"):
                START_SIGNAL.touch()
            else:  # Ctrl+D or end of input is not a start signal
                loop.remove_reader(sys.stdin)
                log("Input closed. Start with --start; stop with Ctrl+C or by closing the window.")

        try:
            if sys.stdin.isatty():
                loop.add_reader(sys.stdin, typed)
            while loop.time() < until:
                if self.chrome.returncode is not None:
                    raise KnownError("The bot's Chrome window was closed.")
                if START_SIGNAL.exists():
                    START_SIGNAL.unlink()
                    if await asyncio.to_thread(mic_in_use, self.profile):
                        return True
                    log("The bot's Chrome isn't using the microphone. Turn it on and try again.")
                await asyncio.sleep(0.2)
            return False
        finally:
            if sys.stdin.isatty():
                loop.remove_reader(sys.stdin)

    async def wait_until_left(self) -> None:
        """Left means the window closed or the microphone was unused for 5 seconds."""
        idle = 0
        while idle < 5 and self.chrome.returncode is None:
            idle = 0 if await asyncio.to_thread(mic_in_use, self.profile) else idle + 1
            await asyncio.sleep(1)

    async def leave(self) -> None:
        if self.chrome and self.chrome.returncode is None:
            self.chrome.terminate()
            await self.chrome.wait()
