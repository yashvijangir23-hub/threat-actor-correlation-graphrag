from datetime import datetime, timezone
from pathlib import Path

import pytest

from tgrag.config import load_settings
from tgrag.pipeline import BuildPipeline
from tgrag.utils.http import SampleHttpClient

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)


@pytest.fixture(scope="session")
def settings():
    return load_settings(None, {"mitre": {"source": "data/samples/mini_attack.json"},
                                "blogs": {"feeds_file": "config/feeds.sample.yaml"}})


@pytest.fixture(scope="session")
def built(settings):
    pipe = BuildPipeline(settings, http=SampleHttpClient(ROOT / "data" / "samples"))
    graph, docs, report = pipe.run()
    return graph, docs, report
