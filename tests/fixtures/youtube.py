"""Real YouTube API clients wired to canned HTTP responses (no network)."""
from googleapiclient.discovery import build
from googleapiclient.http import HttpMock

FAKE_KEY = "FAKEKEY123"


def quota_exceeded_client():
    """Real client whose every request fails with HTTP 403, so errors embed the request URL."""
    http = HttpMock(headers={"status": "403"})
    http.data = b'{"error": {"code": 403, "message": "quota exceeded"}}'
    return build("youtube", "v3", developerKey=FAKE_KEY, http=http, static_discovery=True)
