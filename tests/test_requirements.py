"""Tests for requirements coverage against the originating task card."""

from __future__ import annotations

import json

import pytest

from mira.config import RequirementsConfig
from mira.core import requirements as reqs
from mira.models import WalkthroughConfidenceScore, WalkthroughResult

CARD = (
    "Fix the export button.\n\n"
    "Done means:\n"
    "1. CSV export includes the notary column.\n"
    "2. A unit test covers the new column.\n"
    "- Dates are ISO 8601.\n\n"
    "Hard rules: no secrets, published PR only."
)


def test_extract_criteria_stops_at_next_heading():
    got = reqs.extract_criteria(CARD)
    assert got.startswith("Done means:")
    assert "notary column" in got
    assert "ISO 8601" in got
    assert "Hard rules" not in got


def test_extract_criteria_markdown_and_multiple_sections():
    text = "## Acceptance criteria\n- a works\n## Notes\nbla\nHow to verify:\n- run pnpm test"
    got = reqs.extract_criteria(text)
    assert "a works" in got and "pnpm test" in got and "bla" not in got


def test_prose_line_starting_with_keyword_is_not_a_heading():
    text = "Verify does not run on main pushes, so check PRs.\n\nDone means:\n1. a report"
    got = reqs.extract_criteria(text)
    assert got.startswith("Done means:") and "main pushes" not in got


def test_extract_criteria_none():
    assert reqs.extract_criteria("Just make it faster please.") == ""


def test_html_to_text():
    raw = "<p>Done means:</p><ul><li>a &amp; b</li><li>c</li></ul>"
    text = reqs.html_to_text(raw)
    assert "- a & b" in text and "- c" in text


@pytest.mark.parametrize(
    "branch,want",
    [("nz-task-3921", 3921), ("chv2-task-12", 12), ("feature/foo", None), ("", None)],
)
def test_task_id_from_branch(branch, want):
    assert reqs.task_id_from_branch(branch, r"-task-(\d+)$") == want


def test_task_id_bad_pattern():
    assert reqs.task_id_from_branch("nz-task-1", "(") is None


def test_parse_response_tolerant():
    raw = (
        "```json\n"
        + json.dumps(
            {
                "requirements": [
                    {
                        "criterion": "CSV has notary col",
                        "status": "met",
                        "evidence": "a.py",
                        "confidence": 0.9,
                    },
                    {"criterion": "unit test", "status": "MISSING", "confidence": "0.8"},
                    {"criterion": "weird", "status": "maybe"},
                    {"status": "met"},
                    "junk",
                ]
            }
        )
        + "\n```"
    )
    checks = reqs.parse_requirements_response(raw)
    assert [c.status for c in checks] == ["met", "missing", "unverifiable"]
    assert checks[1].confidence == 0.8
    assert reqs.parse_requirements_response("not json") == []


def _wt(score=5):
    return WalkthroughResult(
        confidence_score=WalkthroughConfidenceScore(score=score, label="x", reason="y")
    )


def _checks(conf=0.9):
    return [
        reqs.RequirementCheck("a", "met", "f.py", 0.9),
        reqs.RequirementCheck("b", "missing", "no test", conf),
    ]


def test_cap_enforce():
    cfg = RequirementsConfig(mode="enforce")
    wt = _wt(5)
    assert reqs.apply_requirements_cap(wt, _checks(), cfg) is True
    assert wt.confidence_score.score == 3
    assert wt.confidence_score.label == "Requirements not met"


def test_cap_report_mode_leaves_score():
    cfg = RequirementsConfig(mode="report")
    wt = _wt(5)
    assert reqs.apply_requirements_cap(wt, _checks(), cfg) is True
    assert wt.confidence_score.score == 5


def test_no_cap_below_confidence_floor_or_already_low():
    cfg = RequirementsConfig(mode="enforce")
    wt = _wt(5)
    assert reqs.apply_requirements_cap(wt, _checks(conf=0.5), cfg) is False
    assert wt.confidence_score.score == 5
    wt2 = _wt(2)
    assert reqs.apply_requirements_cap(wt2, _checks(), cfg) is False
    assert wt2.confidence_score.score == 2


def test_partial_and_unverifiable_never_cap():
    cfg = RequirementsConfig(mode="enforce")
    wt = _wt(5)
    checks = [
        reqs.RequirementCheck("a", "partial", "", 1.0),
        reqs.RequirementCheck("b", "unverifiable", "", 1.0),
    ]
    assert reqs.apply_requirements_cap(wt, checks, cfg) is False
    assert wt.confidence_score.score == 5


def test_render_section():
    cfg = RequirementsConfig(mode="enforce")
    req = reqs.TaskRequirements(
        task_id=7, title="t", criteria="c", from_section=True, url="https://b/tasks/7"
    )
    md = reqs.render_section(req, _checks(), cfg, capped=True)
    assert reqs.REQUIREMENTS_MARKER in md
    assert "[#7](https://b/tasks/7)" in md
    assert "Score capped at 3/5" in md
    # missing rows first
    assert md.index("❌ Missing") < md.index("✅ Met")
    assert reqs.render_section(req, [], cfg, capped=False) == ""


class _Resp:
    def __init__(self, status, data):
        self.status_code = status
        self._data = data

    def json(self):
        return self._data


class _Client:
    def __init__(self, resp, seen):
        self.resp, self.seen = resp, seen

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url, headers=None):
        self.seen.append((url, headers))
        return self.resp


@pytest.fixture
def fake_httpx(monkeypatch):
    import httpx

    seen: list = []
    state = {"resp": _Resp(200, {"title": "Export", "description": CARD})}
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _Client(state["resp"], seen))
    return state, seen


async def test_fetch_requirements(fake_httpx, monkeypatch):
    state, seen = fake_httpx
    monkeypatch.setenv("MIRA_REQUIREMENTS_TOKEN", "tok")
    cfg = RequirementsConfig(
        mode="enforce",
        url_template="http://board/tasks/{task_id}",
        task_link_template="https://ui/tasks/{task_id}",
    )
    req = await reqs.fetch_requirements(cfg, "nz-task-42")
    assert req is not None and req.task_id == 42 and req.from_section
    assert "Hard rules" not in req.criteria
    assert req.url == "https://ui/tasks/42"
    assert seen[0][0] == "http://board/tasks/42"
    assert seen[0][1]["Authorization"] == "Bearer tok"


async def test_fetch_requirements_skips(fake_httpx):
    state, _ = fake_httpx
    cfg = RequirementsConfig(mode="enforce", url_template="http://board/tasks/{task_id}")
    assert await reqs.fetch_requirements(cfg, "feature/x") is None
    assert await reqs.fetch_requirements(RequirementsConfig(mode="enforce"), "nz-task-1") is None
    state["resp"] = _Resp(404, {})
    assert await reqs.fetch_requirements(cfg, "nz-task-1") is None
    state["resp"] = _Resp(200, {"title": "t", "description": "no section here"})
    req = await reqs.fetch_requirements(cfg, "nz-task-1")
    assert req is not None and not req.from_section
    cfg2 = RequirementsConfig(
        mode="enforce", url_template="http://b/{task_id}", require_section=True
    )
    assert await reqs.fetch_requirements(cfg2, "nz-task-1") is None


async def test_check_requirements_llm_error():
    class Boom:
        async def complete(self, *a, **k):
            raise RuntimeError("down")

    req = reqs.TaskRequirements(1, "t", "c", True)
    assert await reqs.check_requirements(Boom(), req, "pr", "diff") == []


async def test_fetch_requirements_bad_template_returns_none(fake_httpx):
    for tpl in ("http://b/{other}", "http://b/{0}", "http://b/{"):
        cfg = RequirementsConfig(mode="enforce", url_template=tpl)
        assert await reqs.fetch_requirements(cfg, "nz-task-1") is None
    cfg = RequirementsConfig(
        mode="enforce", url_template="http://b/{task_id}", task_link_template="x/{nope}"
    )
    assert await reqs.fetch_requirements(cfg, "nz-task-1") is None
