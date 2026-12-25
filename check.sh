#!/bin/sh
# Lint and automated tests. Add --chrome to include the tests that briefly open Chrome windows.
cd "$(dirname "$0")" || exit 1
uv sync -q || exit 1
# The audio tests share the same virtual devices, so they run in order; the rest runs alongside.
(uv run ruff check . && uv run ruff format --check . && uv run pytest -q tests/test_unit.py) &
fast=$!
uv run pytest -q tests/test_pipewire.py tests/test_chrome.py tests/test_cli.py "$@"
sound=$?
wait $fast && [ $sound -eq 0 ]
