"""Runs the real command against the local fake meeting. Arguments: page URL, profile, options."""

import functools
import sys
from pathlib import Path

from meet_voice_agent import cli

url, profile = sys.argv[1], Path(sys.argv[2])
origin = url.rsplit("/", 1)[0]
real_open = cli.open_chrome

cli.PROFILE = profile
cli.Devices = functools.partial(cli.Devices, profile)
cli.meeting_url = lambda _link: url
cli.open_chrome = lambda playwright, _origin: real_open(playwright, origin, profile)
link = [] if "--manual" in sys.argv else ["local"]
# Stands in for the person: the window opens on the test page with the microphone allowed.
cli.ManualMeet.START_PAGE = url
cli.ManualMeet.COMMAND = [*cli.ManualMeet.COMMAND, "--use-fake-ui-for-media-stream"]
sys.argv = ["meet-voice-agent", *link, "--model", "fake", *sys.argv[3:]]
cli.main()
