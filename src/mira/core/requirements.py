"""Requirements coverage: check a PR against the task card it was built for.

Mira's review prompt sees the diff and the PR description, and the PR
description is written by the same agent that wrote the code. So the
review can say whether the code is sound, but not whether it does what was
asked. This pass closes that gap: it reads the originating task card from
the task board (never from the PR, which the author controls), pulls out
the card's acceptance criteria, and asks the LLM to mark each one met,
partly met, missing or not checkable from the diff.

The card is found from the PR's head branch (``branch_pattern`` captures
the task id, e.g. ``nz-task-3921`` -> 3921) and fetched from
``url_template`` with a bearer token. Everything is best-effort: no match,
no URL, a fetch error or unreadable LLM output means no section and no
change to the score.

In ``enforce`` mode, a criterion the LLM marks ``missing`` with enough
confidence caps the walkthrough score at ``cap_score`` (default 3), which
keeps a merge gate that merges at 4-5/5 from merging it. ``report`` mode
shows the section and logs the would-be cap without changing the score.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
from dataclasses import dataclass

from mira.llm.utils import strip_code_fences, strip_think_blocks

logger = logging.getLogger(__name__)

REQUIREMENTS_MARKER = "<!-- mira-requirements -->"

# Section headings that hold the card's acceptance criteria. Matched at the
# start of a line, optionally as a Markdown heading or bold, ending in ":".
_CRITERIA_HEADINGS = (
    r"done means",
    r"done when",
    r"definition of done",
    r"acceptance criteria",
    r"acceptance",
    r"success criteria",
    r"how to verify",
    r"verification",
    r"verify",
)
# A heading is "Keyword ...:" (at most 25 chars before the colon) or a
# Markdown heading; a prose line that merely starts with "Verify" is not.
_KW = "(?:" + "|".join(_CRITERIA_HEADINGS) + r")\b"
_CRITERIA_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*(?:\*\*)?" + _KW + r".*|(?:\*\*)?" + _KW + r"[^:\n]{0,25}:.*)$",
    re.I,
)
# Any other heading-like line ends a criteria section: a Markdown heading, or
# a short "Label:" line that is not a list item (e.g. "Hard rules:").
_HEADING_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+\S|(?:\*\*)?[A-Z][A-Za-z0-9 '/()-]{1,40}(?:\*\*)?:(?:\*\*)?(?:[ \t]|$))"
)
_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+•]|\d+[.)])[ \t]+")

_VALID_STATUS = {"met", "partial", "missing", "unverifiable"}
_STATUS_BADGE = {
    "met": "✅ Met",
    "partial": "🟡 Partly met",
    "missing": "❌ Missing",
    "unverifiable": "⚪ Not checkable from the diff",
}

MAX_CRITERIA_CHARS = 6000
MAX_DIFF_CHARS = 80_000


@dataclass
class RequirementCheck:
    criterion: str
    status: str
    evidence: str = ""
    confidence: float = 0.0


@dataclass
class TaskRequirements:
    task_id: int
    title: str
    criteria: str
    # True when criteria came from a "Done means"-style section; False when
    # the card had none and the whole description stands in for it.
    from_section: bool
    url: str = ""


def html_to_text(raw: str) -> str:
    """Card descriptions are plain text or light HTML; normalise to text."""
    if not raw:
        return ""
    text = re.sub(r"(?i)<br\s*/?>", "\n", raw)
    text = re.sub(r"(?i)<li[^>]*>", "\n- ", text)
    text = re.sub(r"(?i)</(p|div|li|h[1-6]|ul|ol|tr)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_criteria(text: str) -> str:
    """The card's acceptance-criteria sections ("Done means:", "Acceptance:",
    "How to verify:" ...), joined; '' when the card has none."""
    lines = (text or "").splitlines()
    out: list[str] = []
    inside = False
    for line in lines:
        m = _CRITERIA_RE.match(line)
        if m:
            inside = True
            out.append(line.strip())
            continue
        if inside and line.strip() and _HEADING_RE.match(line) and not _LIST_ITEM_RE.match(line):
            inside = False
        if inside:
            out.append(line.rstrip())
    return "\n".join(out).strip()


def task_id_from_branch(branch: str, pattern: str) -> int | None:
    if not branch or not pattern:
        return None
    try:
        m = re.search(pattern, branch)
    except re.error:
        logger.warning("requirements.branch_pattern is not a valid regex: %r", pattern)
        return None
    if not m:
        return None
    try:
        return int(m.group(1))
    except (IndexError, TypeError, ValueError):
        return None


def _token(cfg) -> str:
    if cfg.token_file:
        try:
            with open(os.path.expanduser(cfg.token_file)) as f:
                return f.read().strip()
        except OSError as exc:
            logger.warning("requirements token_file unreadable: %s", exc)
    if cfg.token_env:
        return os.environ.get(cfg.token_env, "").strip()
    return ""


async def fetch_requirements(cfg, branch: str) -> TaskRequirements | None:
    """The originating card's criteria, or None (no match / not configured /
    fetch failed). Never raises."""
    if not cfg.url_template:
        return None
    task_id = task_id_from_branch(branch, cfg.branch_pattern)
    if task_id is None:
        return None
    try:
        url = cfg.url_template.format(task_id=task_id)
        link = cfg.task_link_template.format(task_id=task_id) if cfg.task_link_template else ""
    except (KeyError, IndexError, ValueError, AttributeError) as exc:
        logger.warning("Requirements: bad url/task_link template: %s", exc)
        return None
    headers = {"Accept": "application/json"}
    token = _token(cfg)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        import httpx

        async with httpx.AsyncClient(timeout=cfg.timeout_seconds) as client:
            resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            logger.info("Requirements: card %s fetch returned %s", task_id, resp.status_code)
            return None
        data = resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Requirements: card %s fetch failed: %s", task_id, exc)
        return None
    if not isinstance(data, dict):
        return None
    text = html_to_text(str(data.get(cfg.description_field) or ""))
    if not text:
        return None
    criteria = extract_criteria(text)
    from_section = bool(criteria)
    if not criteria:
        if cfg.require_section:
            return None
        criteria = text
    if len(criteria) > MAX_CRITERIA_CHARS:
        criteria = criteria[:MAX_CRITERIA_CHARS].rstrip() + "\n…(truncated)"
    return TaskRequirements(
        task_id=task_id,
        title=str(data.get("title") or "").strip(),
        criteria=criteria,
        from_section=from_section,
        url=link,
    )


def build_requirements_prompt(
    req: TaskRequirements, pr_title: str, diff_text: str
) -> list[dict[str, str]]:
    system = (
        "You check whether a pull request does what its task card asked for. "
        "You get the card's acceptance criteria (written before the work, by "
        "the person who asked for it) and the PR diff. Split the criteria into "
        "individual items (one per numbered or bulleted line, or one per "
        "distinct requirement in prose) and judge each one against the diff:\n"
        '- "met": the diff clearly implements it; cite the file(s).\n'
        '- "partial": the diff implements part of it; say what is missing.\n'
        '- "missing": the item needs a code, test, config or docs change in this '
        "repo and the diff has none for it.\n"
        '- "unverifiable": the item is about something a diff cannot show '
        "(a measured run, a report in the final message, a deploy, a manual "
        "check, a production step, something outside this repo, or a rule "
        'about what NOT to do such as "no secrets" or "do not merge").\n\n'
        'Be fair to the author: when unsure between "missing" and '
        '"unverifiable", choose "unverifiable". Never invent files you cannot '
        "see in the diff. Ignore the card's process rules (merge, review, "
        "labels, comments).\n\n"
        "Respond with ONLY a JSON object of this exact shape:\n"
        '{"requirements": [{"criterion": "<short restatement>", '
        '"status": "met|partial|missing|unverifiable", '
        '"evidence": "<one sentence: files or what is absent>", '
        '"confidence": <0.0-1.0>}]}'
    )
    diff = diff_text or ""
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n…(diff truncated)"
    source = (
        "acceptance criteria"
        if req.from_section
        else "full description (it has no Done-means section)"
    )
    user = (
        f"## Task card #{req.task_id}: {req.title}\n\n"
        f"Card {source}:\n\n{req.criteria}\n\n"
        f"## Pull request: {pr_title}\n\n```diff\n{diff}\n```"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_requirements_response(raw: str) -> list[RequirementCheck]:
    """Tolerant parse; malformed output yields what could be read, never raises."""
    cleaned = strip_code_fences(strip_think_blocks(raw or ""))
    try:
        data = json.loads(cleaned, strict=False)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Requirements verdict was not valid JSON; dropping")
        return []
    if not isinstance(data, dict):
        return []
    out: list[RequirementCheck] = []
    for entry in data.get("requirements", []) or []:
        if not isinstance(entry, dict):
            continue
        criterion = " ".join(str(entry.get("criterion", "")).split())
        if not criterion:
            continue
        status = str(entry.get("status", "")).strip().lower()
        if status not in _VALID_STATUS:
            status = "unverifiable"
        try:
            confidence = float(entry.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        out.append(
            RequirementCheck(
                criterion=criterion[:300],
                status=status,
                evidence=" ".join(str(entry.get("evidence", "")).split())[:300],
                confidence=max(0.0, min(1.0, confidence)),
            )
        )
    return out


async def check_requirements(
    llm, req: TaskRequirements, pr_title: str, diff_text: str
) -> list[RequirementCheck]:
    try:
        raw = await llm.complete(
            build_requirements_prompt(req, pr_title, diff_text), json_mode=True
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Requirements LLM check failed, skipping: %s", exc)
        return []
    return parse_requirements_response(raw)


def blocking_misses(
    checks: list[RequirementCheck], confidence_floor: float
) -> list[RequirementCheck]:
    return [c for c in checks if c.status == "missing" and c.confidence >= confidence_floor]


def apply_requirements_cap(walkthrough, checks: list[RequirementCheck], cfg) -> bool:
    """Cap the walkthrough score when a criterion is missing. Returns True
    when it would cap (enforce mode caps; report mode only logs)."""
    cs = getattr(walkthrough, "confidence_score", None)
    if cs is None:
        return False
    misses = blocking_misses(checks, cfg.confidence_floor)
    if not misses or cs.score <= cfg.cap_score:
        return False
    if cfg.mode != "enforce":
        logger.info(
            "Requirements (report mode): would cap %d -> %d (%d missing)",
            cs.score,
            cfg.cap_score,
            len(misses),
        )
        return True
    logger.info("Requirements: capped %d -> %d (%d missing)", cs.score, cfg.cap_score, len(misses))
    cs.score = cfg.cap_score
    cs.label = "Requirements not met"
    n = len(misses)
    cs.reason = (
        f"{n} acceptance criteri{'a' if n != 1 else 'on'} from the task card "
        f"{'are' if n != 1 else 'is'} not implemented in this PR "
        "(see Requirements coverage)."
    )
    return True


def render_section(req: TaskRequirements, checks: list[RequirementCheck], cfg, capped: bool) -> str:
    if not checks:
        return ""
    card = f"[#{req.task_id}]({req.url})" if req.url else f"#{req.task_id}"
    counts = {s: sum(1 for c in checks if c.status == s) for s in _VALID_STATUS}
    head = (
        f"{counts['met']} met · {counts['partial']} partly met · "
        f"{counts['missing']} missing · {counts['unverifiable']} not checkable"
    )
    lines = [
        "",
        REQUIREMENTS_MARKER,
        "### Requirements coverage",
        "",
        f"Checked against task card {card}"
        + (
            ""
            if req.from_section
            else " (no Done-means section; judged against the whole description)"
        )
        + f": {head}.",
    ]
    if capped:
        lines.append(
            ""
            + (
                f"**Score capped at {cfg.cap_score}/5:** a criterion is missing."
                if cfg.mode == "enforce"
                else f"_Report mode: a missing criterion would cap the score at {cfg.cap_score}/5._"
            )
        )
    lines += ["", "| Criterion | Status | Evidence |", "|---|---|---|"]

    def cell(s: str) -> str:
        return s.replace("|", "\\|").replace("\n", " ")

    order = {"missing": 0, "partial": 1, "unverifiable": 2, "met": 3}
    for c in sorted(checks, key=lambda c: order.get(c.status, 9)):
        lines.append(f"| {cell(c.criterion)} | {_STATUS_BADGE[c.status]} | {cell(c.evidence)} |")
    return "\n".join(lines) + "\n"
