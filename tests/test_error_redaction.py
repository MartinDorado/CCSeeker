"""
API keys must never appear in messages shown to users or written to logs.

googleapiclient puts the full request URL, including ?key=<API key>, in str(HttpError).
"""
import logging

import pytest

from app.core.errors import redact_secrets
from app.core.pipeline import PipelineConfig, run_search_pipeline
from app.core.seed_topics import analyze_seed_channel
from app.core.youtube_api import search_channels_hybrid
from tests.fixtures.youtube import FAKE_KEY, quota_exceeded_client


@pytest.mark.parametrize("text, expected", [
    ("https://x.test/search?key=SECRET&alt=json", "https://x.test/search?key=[REDACTED]&alt=json"),
    ("https://x.test/search?q=a&key=SECRET returned", "https://x.test/search?q=a&key=[REDACTED] returned"),
    ('<HttpError "https://x.test/?key=SECRET">', '<HttpError "https://x.test/?key=[REDACTED]">'),
    ("quota exceeded", "quota exceeded"),
])
def test_redact_secrets(text, expected):
    assert redact_secrets(text) == expected


def test_search_warnings_hide_key_but_keep_the_cause():
    warnings = search_channels_hybrid(quota_exceeded_client(), "manga", "").warnings

    assert len(warnings) == 2  # video search and channel-name search both failed
    for warning in warnings:
        assert FAKE_KEY not in warning
        assert "quota exceeded" in warning


class _StatsFail:
    """Cache stand-in: search succeeds, then the channel stats request hits the quota."""

    def search_channels_cached(self, query, region, max_videos):
        return [{"channel_id": "UC1", "channel_title": "A", "match_score": 10}]

    def get_channel_stats_cached(self, channel_ids):
        return quota_exceeded_client().channels().list(part="id", id="UC1").execute()


def _run_failing_pipeline():
    return run_search_pipeline(None, "manga", "", PipelineConfig(), cache_functions=_StatsFail())


def test_pipeline_error_hides_key_and_traceback():
    error = _run_failing_pipeline().error

    assert "quota exceeded" in error
    assert FAKE_KEY not in error
    assert "Traceback" not in error


def test_pipeline_logs_traceback_without_key(caplog):
    with caplog.at_level(logging.ERROR):
        _run_failing_pipeline()

    assert "Traceback" in caplog.text
    assert FAKE_KEY not in caplog.text


def test_seed_channel_error_hides_key():
    result = analyze_seed_channel(quota_exceeded_client(), "UC1")

    assert "quota exceeded" in result.error
    assert FAKE_KEY not in result.error


def test_seed_video_error_hides_key(monkeypatch):
    from app.core import seed_topics
    from app.core.youtube_api import ChannelStatsResult

    monkeypatch.setattr(seed_topics, "get_channel_stats", lambda *a, **k: ChannelStatsResult(
        stats=[{"channel_id": "UC1", "uploads_playlist_id": "UU1", "subscribers": 1}]))
    monkeypatch.setattr(seed_topics, "get_video_details", lambda youtube, **k:
                        youtube.videos().list(part="id", id="v").execute())

    result = analyze_seed_channel(quota_exceeded_client(), "UC1")

    assert "Failed to fetch videos" in result.error
    assert FAKE_KEY not in result.error
