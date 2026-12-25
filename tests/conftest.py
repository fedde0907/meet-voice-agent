import pytest


def pytest_addoption(parser):
    parser.addoption("--chrome", action="store_true", help="also run tests that open Chrome")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--chrome"):
        for item in items:
            if "chrome" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="runs only with --chrome"))
