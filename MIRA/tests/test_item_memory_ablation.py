from t2m_agent.config import load_run_config
from t2m_agent.optimizer.runner import _stateless_refine_targets


def test_item_memory_is_enabled_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_ITEM_MEMORY", raising=False)
    assert load_run_config().item_memory is True


def test_item_memory_can_be_disabled(monkeypatch):
    monkeypatch.setenv("ENABLE_ITEM_MEMORY", "0")
    assert load_run_config().item_memory is False


def test_stateless_targets_keep_only_current_failures():
    assert _stateless_refine_targets(["clear piano", "", "warm atmosphere"]) == {
        "locked_passed": [],
        "persistent_failed": [],
        "focus_failed": ["clear piano", "warm atmosphere"],
        "deferred_failed": [],
    }
