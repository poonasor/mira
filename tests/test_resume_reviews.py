"""Startup resume of reviews a restart killed."""

from __future__ import annotations

import asyncio

import pytest

from mira.platforms.resume_reviews import (
    LOST_MIN_SECONDS,
    WINDOW_SECONDS,
    OpenPR,
    is_killed_stub,
    load_seen,
    resume_interrupted,
    select_resumes,
)

NOW = 1_000_000.0


def _pr(**overrides: object) -> OpenPR:
    base = {
        "owner": "poonasor",
        "repo": "demo",
        "number": 1,
        "title": "fix",
        "url": "https://github.com/poonasor/demo/pull/1",
        "created_at": NOW - 3600,
        "draft": False,
        "private": True,
        "installation_id": 7,
        "comment_body": "",
    }
    base.update(overrides)
    return OpenPR(**base)  # type: ignore[arg-type]


def test_stub_is_a_killed_run() -> None:
    assert is_killed_stub("<!-- mira-walkthrough -->\n*🔍 Reviewing this PR…*\n")
    assert is_killed_stub("Code review in progress…")
    assert not is_killed_stub("*3 files reviewed*")
    assert not is_killed_stub("Review failed … LLMError")
    assert not is_killed_stub("Confidence: 5/5\n*2 files reviewed*")


def test_selects_stub_and_unseen_lost_webhook_only() -> None:
    stub = _pr(
        number=1,
        url="https://example/1",
        comment_body="Reviewing this PR…",
        created_at=NOW - 7200,
    )
    lost = _pr(number=2, url="https://example/2", comment_body="", created_at=NOW - 3600)
    fresh = _pr(number=3, url="https://example/3", comment_body="", created_at=NOW - 60)
    seen = _pr(number=4, url="https://example/4", comment_body="")
    old = _pr(
        number=5, url="https://example/5", comment_body="", created_at=NOW - WINDOW_SECONDS - 10
    )
    unread = _pr(number=6, url="https://example/6", comment_body=None)
    draft = _pr(number=7, url="https://example/7", draft=True, comment_body="Reviewing this PR")
    done = _pr(number=8, url="https://example/8", comment_body="*1 files reviewed*")

    chosen = select_resumes(
        [done, draft, unread, old, seen, fresh, lost, stub],
        NOW,
        {"https://example/4"},
    )
    assert [pr.number for pr in chosen] == [1, 2]
    assert LOST_MIN_SECONDS == 20 * 60


def test_seen_expires() -> None:
    raw = '{"urls": {"https://example/old": 1, "https://example/new": %s}}' % (NOW - 60)
    assert load_seen(raw, NOW) == {"https://example/new"}
    assert load_seen("not-json", NOW) == set()


@pytest.mark.asyncio
async def test_resume_respects_concurrency_and_records_only_lost() -> None:
    current = 0
    peak = 0
    started: list[int] = []

    async def run_review(pr: OpenPR) -> None:
        nonlocal current, peak
        current += 1
        peak = max(peak, current)
        started.append(pr.number)
        await asyncio.sleep(0.02)
        current -= 1

    stub = _pr(number=1, url="https://example/1", comment_body="Reviewing this PR")
    lost = _pr(number=2, url="https://example/2", comment_body="")
    recorded = await resume_interrupted(
        [stub, lost],
        now=NOW,
        seen=set(),
        run_review=run_review,
        concurrency=1,
    )
    assert started == [1, 2]
    assert peak == 1
    assert recorded == ["https://example/2"]
