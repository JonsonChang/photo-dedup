from functools import partial

import pytest

from photo_dedup import core


@pytest.fixture
def scan(tmp_path_factory):
    """使用獨立暫存快取的掃描，同一個測試內的多次掃描共用快取。"""
    return partial(core.scan, cache_path=tmp_path_factory.mktemp("快取") / "cache.sqlite")
