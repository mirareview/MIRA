import re
from typing import Any, Dict, List, Optional

from t2m_agent.schemas import Requirement


def default_memory(requirements: List[str]) -> Dict[str, Any]:
    return {
        "requirement_state": {
            req: {
                "last_status": "uncertain",
                "pass_streak": 0,
                "fail_streak": 0,
                "last_round": 0,
            }
            for req in requirements
        },
        "history": [],
        "locked_repair_phrases": [],
        "policy": {
            "lock_pass_streak": 2,
            "persistent_fail_streak": 2,
            "max_focus_failed": 6,
            "experience_window": 2,
            "max_locked_repair_phrases": 3,
        },
    }


def ensure_memory(
    memory: Dict[str, Any] | None, requirements: List[str]
) -> Dict[str, Any]:
    if not isinstance(memory, dict):
        memory = default_memory(requirements)
    req_state = memory.get("requirement_state")
    if not isinstance(req_state, dict):
        req_state = {}
    for req in requirements:
        req_state.setdefault(
            req,
            {
                "last_status": "uncertain",
                "pass_streak": 0,
                "fail_streak": 0,
                "last_round": 0,
            },
        )
    memory["requirement_state"] = req_state
    memory.setdefault("history", [])
    memory.setdefault("locked_repair_phrases", [])
    memory.setdefault("policy", default_memory([])["policy"])
    return memory


def update_memory(
    memory: Dict[str, Any],
    requirements: List[str],
    round_idx: int,
    passed: List[str],
    failed: List[str],
    experience_note: str = "",
) -> None:
    passed_set = set(passed)
    failed_set = set(failed)
    req_state = memory.setdefault("requirement_state", {})
    for req in requirements:
        row = req_state.setdefault(req, {})
        if req in passed_set:
            row["last_status"] = "pass"
            row["pass_streak"] = int(row.get("pass_streak", 0)) + 1
            row["fail_streak"] = 0
        elif req in failed_set:
            row["last_status"] = "fail"
            row["fail_streak"] = int(row.get("fail_streak", 0)) + 1
            row["pass_streak"] = 0
        else:
            row["last_status"] = "uncertain"
            row["pass_streak"] = 0
            row["fail_streak"] = 0
        row["last_round"] = round_idx
    memory.setdefault("history", []).append(
        {
            "round": round_idx,
            "passed": passed,
            "failed": failed,
            "experience_note": experience_note,
        }
    )


def build_refine_targets(
    memory: Dict[str, Any],
    failed: List[str],
    requirements_structured: List[Requirement],
) -> Dict[str, List[str]]:
    policy = memory.get("policy", {}) or {}
    lock_pass_streak = int(policy.get("lock_pass_streak", 2))
    persistent_fail_streak = int(policy.get("persistent_fail_streak", 2))
    max_focus_failed = int(policy.get("max_focus_failed", 6))
    req_state = memory.get("requirement_state", {}) or {}
    locked_passed = [
        req
        for req, row in req_state.items()
        if int((row or {}).get("pass_streak", 0)) >= lock_pass_streak
    ]
    persistent_failed = [
        req
        for req, row in req_state.items()
        if int((row or {}).get("fail_streak", 0)) >= persistent_fail_streak
        and req in failed
    ]
    meta = {req.text: req for req in requirements_structured}

    def priority(req: str) -> str:
        return meta.get(req, Requirement(req)).repair_priority

    focus: List[str] = []
    for wanted in ("normal", "low"):
        for req in persistent_failed + failed:
            if req in failed and priority(req) == wanted and req not in focus:
                focus.append(req)
    if not focus:
        focus = list(failed)
    focus = focus[:max_focus_failed]
    return {
        "locked_passed": locked_passed,
        "persistent_failed": [req for req in persistent_failed if req in focus],
        "focus_failed": focus,
        "deferred_failed": [req for req in failed if req not in focus],
    }


def recent_experience_notes(memory: Dict[str, Any]) -> List[str]:
    policy = memory.get("policy", {}) or {}
    window = int(policy.get("experience_window", 2))
    rows = memory.get("history", []) if isinstance(memory.get("history"), list) else []
    notes: List[str] = []
    for row in rows[-window:]:
        note = str((row or {}).get("experience_note") or "").strip()
        if note:
            notes.append(f"Round {row.get('round')}: {note}")
    return notes


def update_locked_repair_phrases(
    memory: Dict[str, Any],
    patch: str,
    previous_failed: List[str],
    passed: List[str],
    hit_delta: Optional[float],
) -> List[str]:
    existing = [
        str(x).strip()
        for x in memory.get("locked_repair_phrases", [])
        if str(x).strip()
    ]
    if not patch or hit_delta is None or hit_delta < 0:
        return existing
    resolved = [req for req in previous_failed if req in set(passed)]
    if not resolved:
        return existing
    additions = _extract_success_phrases(patch, resolved)
    for phrase in additions:
        if phrase not in existing:
            existing.append(phrase)
    max_locked = int((memory.get("policy") or {}).get("max_locked_repair_phrases", 3))
    memory["locked_repair_phrases"] = existing[-max_locked:]
    return memory["locked_repair_phrases"]


def _extract_success_phrases(patch: str, resolved_requirements: List[str]) -> List[str]:
    chunks = [
        x.strip(" -") for x in re.split(r"(?<=[.!?])\s+|;\s+", patch) if x.strip(" -")
    ]
    req_tokens = {
        tok
        for req in resolved_requirements
        for tok in re.findall(r"[a-z0-9]+", req.lower())
        if len(tok) >= 4
    }
    scored = []
    for idx, chunk in enumerate(chunks):
        tokens = set(re.findall(r"[a-z0-9]+", chunk.lower()))
        scored.append((len(tokens & req_tokens), -idx, chunk[:260].rstrip()))
    scored.sort(reverse=True)
    return [chunk for score, _idx, chunk in scored[:2] if chunk]
