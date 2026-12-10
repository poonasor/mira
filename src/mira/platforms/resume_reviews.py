"""Re-queue reviews a process restart killed.

The in-memory review slot dies with the process, and GitHub does not
redeliver the webhook. A walkthrough left on the reviewing stub is a dead
run. An open PR from the last day with no walkthrough at all, and not
already tried, is a webhook that never arrived. Everything else is left
alone: a finished review, a docs-only skip, and week-old unscored PRs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import httpx

from mira.platforms.github.auth import _GITHUB_API_URL

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 24 * 60 * 60
LOST_MIN_SECONDS = 20 * 60
MAX_PER_START = 10
MAX_REPOS = 40
SEEN_KEY = "resume_seen_v1"
_STUBS = ("Reviewing this PR", "Code review in progress")
_DONE = ("files reviewed", "Review failed", "Walkthrough was not generated")


@dataclass(frozen=True)
class OpenPR:
    owner: str
    repo: str
    number: int
    title: str
    url: str
    created_at: float
    draft: bool
    private: bool
    installation_id: int
    # None means the comment read failed. Do not treat that as a lost webhook.
    comment_body: str | None = None


def is_killed_stub(body: str) -> bool:
    """True when the walkthrough is still the placeholder a dead run left."""
    if any(marker in body for marker in _DONE):
        return False
    if "Confidence:" in body and not any(marker in body for marker in _STUBS):
        return False
    return any(marker in body for marker in _STUBS)


def select_resumes(prs: list[OpenPR], now: float, seen: set[str]) -> list[OpenPR]:
    """Oldest first, at most MAX_PER_START, inside the last day."""
    chosen: list[OpenPR] = []
    for pr in sorted(prs, key=lambda item: item.created_at):
        if pr.draft or pr.created_at <= 0:
            continue
        age = now - pr.created_at
        if age < 0 or age > WINDOW_SECONDS:
            continue
        body = pr.comment_body
        if body and is_killed_stub(body):
            chosen.append(pr)
        elif body == "" and LOST_MIN_SECONDS <= age and pr.url not in seen:
            chosen.append(pr)
        if len(chosen) >= MAX_PER_START:
            break
    return chosen


def seen_times(raw: str | None, now: float) -> dict[str, float]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    urls = data.get("urls") if isinstance(data, dict) else None
    if not isinstance(urls, dict):
        return {}
    return {
        url: float(ts)
        for url, ts in urls.items()
        if isinstance(ts, (int, float)) and now - float(ts) < WINDOW_SECONDS
    }


def load_seen(raw: str | None, now: float) -> set[str]:
    return set(seen_times(raw, now))


def dump_seen(seen_at: dict[str, float], now: float) -> str:
    fresh = {url: ts for url, ts in seen_at.items() if now - ts < WINDOW_SECONDS}
    return json.dumps({"urls": fresh})


async def resume_interrupted(
    prs: list[OpenPR],
    *,
    now: float,
    seen: set[str],
    run_review: Callable[[OpenPR], Awaitable[None]],
    concurrency: int,
) -> list[str]:
    """Run the selected reviews, never more than ``concurrency`` at once.

    Returns the URLs of lost-webhook resumes, which the caller records so a
    docs-only skip (no comment posted) is not retried on the next start.
    A stub is not recorded: the next start reads the comment again.
    """
    selected = select_resumes(prs, now, seen)
    if not selected:
        return []
    limit = max(1, concurrency)
    sem = asyncio.Semaphore(limit)
    lost: list[str] = []

    async def _one(pr: OpenPR) -> None:
        from mira.platforms.handlers import review_tracker

        repo_full = f"{pr.owner}/{pr.repo}"
        if review_tracker.get_active():
            active = {(job.repo, job.pr_number) for job in review_tracker.get_active()}
            if (repo_full, pr.number) in active:
                logger.info("Resume skipped, review already running: %s", pr.url)
                return
        async with sem:
            logger.info("Resuming review %s", pr.url)
            await run_review(pr)
            if pr.comment_body == "":
                lost.append(pr.url)

    await asyncio.gather(*(_one(pr) for pr in selected), return_exceptions=False)
    return lost


def _parse_time(value: str) -> float:
    from datetime import datetime

    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


async def _github_get(token: str, url: str) -> Any:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get(url, headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub GET {url} → {resp.status_code}")
    return resp.json()


async def collect_open_prs(app_auth: Any) -> list[OpenPR]:
    """Recent open PRs on the GitHub repos this install already knows."""
    from mira.dashboard.api import _app_db

    repos = [
        repo
        for repo in _app_db.list_repos()
        if repo.platform == "github" and repo.installation_id
    ]
    repos.sort(key=lambda repo: repo.updated_at or 0, reverse=True)
    found: list[OpenPR] = []
    cutoff = time.time() - WINDOW_SECONDS
    for repo in repos[:MAX_REPOS]:
        try:
            token = await app_auth.get_installation_token(int(repo.installation_id))
            url = (
                f"{_GITHUB_API_URL}/repos/{repo.owner}/{repo.repo}/pulls"
                "?state=open&sort=updated&direction=desc&per_page=10"
            )
            pulls = await _github_get(token, url)
        except Exception as exc:
            logger.warning("Resume list failed for %s/%s: %s", repo.owner, repo.repo, exc)
            continue
        if not isinstance(pulls, list):
            continue
        for pull in pulls:
            created = _parse_time(pull["created_at"])
            updated = _parse_time(pull["updated_at"])
            if created < cutoff and updated < cutoff:
                continue
            number = int(pull["number"])
            comment = await _walkthrough_body(token, repo.owner, repo.repo, number)
            found.append(
                OpenPR(
                    owner=repo.owner,
                    repo=repo.repo,
                    number=number,
                    title=pull.get("title") or "",
                    url=pull["html_url"],
                    created_at=created,
                    draft=bool(pull.get("draft")),
                    private=bool(repo.private),
                    installation_id=int(repo.installation_id),
                    comment_body=comment,
                )
            )
    return found


async def _walkthrough_body(token: str, owner: str, repo: str, number: int) -> str | None:
    url = f"{_GITHUB_API_URL}/repos/{owner}/{repo}/issues/{number}/comments?per_page=100"
    try:
        comments = await _github_get(token, url)
    except Exception as exc:
        logger.warning("Resume comment read failed for %s/%s#%s: %s", owner, repo, number, exc)
        return None
    if not isinstance(comments, list):
        return None
    for comment in comments:
        body = comment.get("body") or ""
        if "<!-- mira-walkthrough -->" in body:
            return body
    return ""


async def _run_one(app_auth: Any, bot_name: str, pr: OpenPR) -> None:
    from mira.platforms.handlers import run_pr_review
    from mira.providers import create_provider

    provider = create_provider(
        "github", partial(app_auth.get_installation_token, pr.installation_id)
    )
    await run_pr_review(
        provider,
        pr.owner,
        pr.repo,
        pr.number,
        pr.url,
        pr.private,
        bot_name,
        pr_title=pr.title,
    )


async def resume_killed_reviews(app_auth: Any, bot_name: str) -> None:
    """Startup entry. Failures are logged; they must not stop the server."""
    from mira.config import load_config
    from mira.dashboard.api import _app_db

    now = time.time()
    seen_at = seen_times(_app_db.get_setting(SEEN_KEY), now)
    prs = await collect_open_prs(app_auth)
    concurrency = load_config().llm.max_concurrency or 2
    lost = await resume_interrupted(
        prs,
        now=now,
        seen=set(seen_at),
        run_review=lambda pr: _run_one(app_auth, bot_name, pr),
        concurrency=concurrency,
    )
    if not lost:
        return
    for url in lost:
        seen_at[url] = now
    _app_db.set_setting(SEEN_KEY, dump_seen(seen_at, now))
