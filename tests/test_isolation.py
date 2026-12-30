"""The test suite clears feedback stores, so it must never be able to reach real ones."""
import importlib
from pathlib import Path

import pytest
from dotenv import load_dotenv

APP_DIR = Path(__file__).parent.parent / "app"


@pytest.mark.parametrize("module", ["app.analytics.feedback_tracker", "analytics.feedback_tracker"])
def test_feedback_store_is_a_throwaway_file(module):
    tracker = importlib.import_module(module)
    load_dotenv()  # what importing the app does; must not bring real credentials in

    store = tracker._get_store()

    assert isinstance(store, tracker.JSONFeedbackStore)
    assert APP_DIR not in Path(store._filepath).parents
