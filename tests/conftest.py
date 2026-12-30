from functools import partial

import pytest

from photo_dedup import core


@pytest.fixture
def decisions_path(tmp_path_factory):
    """同一個測試內的掃描、記錄決定與移走共用的暫存確認紀錄。"""
    return tmp_path_factory.mktemp("決定") / "decisions.sqlite"


@pytest.fixture
def scan(tmp_path_factory, decisions_path):
    """使用獨立暫存快取的掃描，同一個測試內的多次掃描共用快取。"""
    cache_path = tmp_path_factory.mktemp("快取") / "cache.sqlite"
    return partial(core.scan, cache_path=cache_path, decisions_path=decisions_path)


@pytest.fixture
def keep_all(decisions_path):
    return partial(core.keep_all, decisions_path=decisions_path)


@pytest.fixture
def move(decisions_path):
    return partial(core.move, decisions_path=decisions_path)
