"""Suite-wide isolation: tests clear feedback stores, so keep them away from real data."""
import os
import sys
from pathlib import Path

import pytest

# load_dotenv() never overrides variables that are already set, so blanking these
# before any app import keeps the real credentials in .env out of the test process.
os.environ["SUPABASE_URL"] = ""
os.environ["SUPABASE_SERVICE_KEY"] = ""

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "app")]


@pytest.fixture(autouse=True)
def isolated_feedback_file(tmp_path, monkeypatch):
    """Redirect local feedback to a temp file; the module is imported under two names."""
    for module in ("app.analytics.feedback_tracker", "analytics.feedback_tracker"):
        monkeypatch.setattr(f"{module}.FEEDBACK_FILE", str(tmp_path / "isolated_feedback.json"))
