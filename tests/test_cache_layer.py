"""Failed searches must not be cached: a quota error would otherwise hide results for 3 days."""
import os
import sys
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from cache import cache_layer
from tests.fixtures.youtube import quota_exceeded_client


@pytest.fixture(autouse=True)
def clear_st_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _working_client():
    client = MagicMock()
    client.search.return_value.list.return_value.execute.return_value = {"items": [{
        "id": {"channelId": "UC1"},
        "snippet": {"channelId": "UC1", "channelTitle": "Manga World", "title": "Manga World"},
    }]}
    return client


def _search(client, query):
    with patch.object(cache_layer, "_get_youtube", return_value=client):
        channels = cache_layer.CacheFunctionsAdapter("fp", "key").search_channels_cached(query, "", 50)
    return [c["channel_id"] for c in channels]


@pytest.mark.parametrize("query", ["manga", "manga, anime"])
def test_search_recovers_after_api_failure(query):
    assert _search(quota_exceeded_client(), query) == []
    assert _search(_working_client(), query) == ["UC1"]


@pytest.mark.parametrize("query", ["manga", "manga, anime"])
def test_successful_search_is_served_from_cache(query):
    assert _search(_working_client(), query) == ["UC1"]
    assert _search(quota_exceeded_client(), query) == ["UC1"]


def test_partial_results_are_returned_when_only_name_search_fails():
    from googleapiclient.errors import HttpError

    client = _working_client()
    found = client.search.return_value.list.return_value.execute.return_value
    error = HttpError(resp=MagicMock(status=403, reason="quota exceeded"), content=b"{}")
    client.search.return_value.list.return_value.execute.side_effect = [found, error]

    with patch.object(cache_layer.st, "warning") as warning:
        assert _search(client, "manga") == ["UC1"]
    assert "Channel name search failed" in warning.call_args.args[0]
