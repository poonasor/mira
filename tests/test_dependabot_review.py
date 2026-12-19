"""Offline through GitHub's formal review boundary; never post fixture verdicts."""

import json
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mira.config import FilterConfig, MiraConfig
from mira.core.dependabot import MAX_DIFF_BYTES, coverage_error
from mira.core.diff_parser import parse_diff
from mira.core.engine import ReviewEngine
from mira.core.file_filter import filter_files
from mira.exceptions import ProviderError, ResponseParseError
from mira.llm.response_parser import parse_llm_response, parse_walkthrough_response
from mira.models import DependabotSnapshot
from mira.providers.github import GitHubProvider

BASE = "b" * 40
HEAD = "a" * 40
URL = "https://github.com/example/project/pull/1"
LOCK = """diff --git a/package-lock.json b/package-lock.json
--- a/package-lock.json
+++ b/package-lock.json
@@ -100,4 +100,4 @@
     "node_modules/protobufjs": {
-      "version": "7.6.5",
-      "resolved": "https://registry.npmjs.org/protobufjs/-/protobufjs-7.6.5.tgz",
+      "version": "7.6.6",
+      "resolved": "https://registry.npmjs.org/protobufjs/-/protobufjs-7.6.6.tgz",
       "hasInstallScript": true,
@@ -200,2 +200,2 @@
     "node_modules/parent/node_modules/semver": {
-      "version": "6.3.1",
+      "version": "6.3.2",
"""
MANIFEST = """diff --git a/package.json b/package.json
--- a/package.json
+++ b/package.json
@@ -12 +12 @@
-    "protobufjs": "^7.6.5",
+    "protobufjs": "^7.6.6",
"""
SNAPSHOT = DependabotSnapshot(BASE, 1, 3, 3)


@pytest.mark.parametrize("name", ["package-lock.json", "functions/pnpm-lock.yaml", "yarn.lock"])
def test_narrow_exception_preserves_default_and_explicit_rules(name):
    files = parse_diff(LOCK.replace("package-lock.json", name)).files
    config = FilterConfig()
    assert filter_files(files, config, dependabot_npm=True) == files
    assert not filter_files(files, config)
    explicit = FilterConfig(exclude_patterns=[name])
    assert not filter_files(files, explicit, dependabot_npm=True)
    for path in ("docs/package-lock.json", "poetry.lock", "other.lock", "logo.svg"):
        assert not filter_files([replace(files[0], path=path)], config, dependabot_npm=True)
    assert not filter_files([replace(files[0], is_binary=True)], config, dependabot_npm=True)


def test_bound_and_partial_inputs():
    files = parse_diff(LOCK).files
    assert not coverage_error(SNAPSHOT, files, MAX_DIFF_BYTES)
    assert coverage_error(SNAPSHOT, files, MAX_DIFF_BYTES + 1)
    assert coverage_error(SNAPSHOT, [replace(files[0], hunks=[])], 100)
    assert coverage_error(replace(SNAPSHOT, additions=4), files, 100)
    assert coverage_error(replace(SNAPSHOT, deletions=4), files, 100)
    assert coverage_error(replace(SNAPSHOT, changed_files=2), files, 100)
    assert not coverage_error(
        DependabotSnapshot(BASE, 2, 4, 4), parse_diff(LOCK + MANIFEST).files, 500
    )


@pytest.mark.parametrize("score", [{}, {"score": True}, {"score": "5"}, {"score": 6}, None])
def test_never_default_or_coerce_score(score):
    with pytest.raises(ResponseParseError):
        parse_walkthrough_response(
            json.dumps({"summary": "Change", "confidence_score": score}),
            require_explicit_score=True,
        )


@pytest.mark.parametrize(
    "raw", ["{}", '{"comments":[],"summary":"ok","metadata":{"reviewed_files":1}']
)
def test_no_salvaged_coverage(raw):
    with pytest.raises(ResponseParseError):
        parse_llm_response(raw, salvage=True, required_files=1)


@pytest.fixture
def github(monkeypatch):
    provider = GitHubProvider(token="test")
    client = MagicMock()
    repo = client.get_repo.return_value
    pr = repo.get_pull.return_value
    pr.user.login, pr.user.type, pr.user.id = "dependabot[bot]", "Bot", 49699333
    pr.head.ref = "dependabot/npm_and_yarn/group"
    pr.head.repo.full_name = "example/project"
    pr.head.sha, pr.base.sha, pr.base.ref = HEAD, BASE, "main"
    pr.changed_files, pr.additions, pr.deletions = 1, 3, 3
    pr.number, pr.html_url, pr.title, pr.body = 1, URL, "Bump dependencies", ""
    monkeypatch.setattr(provider, "_make_client", lambda token: client)
    monkeypatch.setattr(provider, "get_compare_diff", AsyncMock(return_value=LOCK))
    return provider, repo, pr


@pytest.mark.parametrize(
    ("attr", "value"),
    [
        ("user.login", "dependabot"),
        ("user.type", "User"),
        ("user.id", 1),
        ("head.repo.full_name", "fork/project"),
        ("head.ref", "dependabot/pip/example"),
    ],
)
async def test_branch_or_login_alone_is_not_identity(github, attr, value):
    provider, _, pr = github
    pr.configure_mock(**{attr: value})
    assert (await provider.get_pr_info(URL)).dependabot_snapshot is None


async def test_unpinned_comparison_rejected(github):
    provider, _, pr = github
    pr.head.sha = "short"
    with pytest.raises(ProviderError):
        await provider.get_pr_diff(await provider.get_pr_info(URL))
    provider.get_compare_diff.assert_not_called()


@pytest.fixture
def engine(github, monkeypatch, tmp_path):
    provider, _, _ = github
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for method, result in (
        ("start_check_run", 17),
        ("finish_check_run", None),
        ("get_all_bot_threads", []),
        ("find_bot_comment", 1),
        ("update_comment", None),
        ("get_file_history", {}),
    ):
        monkeypatch.setattr(provider, method, AsyncMock(return_value=result))
    config = MiraConfig()
    config.review.auto_resolve_conversations = False
    config.review.code_context = False
    config.review.blast_radius = False
    config.review.overlap.enabled = False
    config.review.requirements.mode = "off"
    config.review.secrets_scan = False
    config.review.osv_scan = False
    llm = MagicMock(usage={})
    llm.count_tokens.side_effect = lambda text: len(text) // 3
    llm.review = AsyncMock(return_value=_review(1))
    llm.complete_with_tools = AsyncMock(return_value=_review(1))
    llm.walkthrough = AsyncMock(return_value=_walkthrough(3))
    return ReviewEngine(config=config, llm=llm, provider=provider)


def _review(count, skipped=None):
    return json.dumps(
        {
            "comments": [],
            "summary": "Checked protobufjs and nested semver resolutions.",
            "metadata": {"reviewed_files": count, "skipped_reason": skipped},
        }
    )


def _walkthrough(score):
    return json.dumps(
        {"summary": "Dependency changes", "confidence_score": {"score": score, "reason": "Test"}}
    )


@pytest.mark.parametrize(("mixed", "score"), [(False, 3), (True, 4)])
async def test_dependency_data_reaches_both_passes_and_pinned_review(engine, github, mixed, score):
    provider, repo, pr = github
    if mixed:
        pr.changed_files, pr.additions, pr.deletions = 2, 4, 4
        provider.get_compare_diff.return_value += MANIFEST
        engine.llm.review.return_value = _review(2)
    engine.llm.walkthrough.return_value = _walkthrough(score)
    result = await engine.review_pr(URL)
    info, base, head = provider.get_compare_diff.await_args.args
    assert (base, head) == (BASE, HEAD)
    assert info.dependabot_snapshot.changed_files == pr.changed_files
    assert result.reviewed_files == pr.changed_files
    for call in (engine.llm.review, engine.llm.walkthrough):
        prompt = call.await_args.args[0][-1]["content"]
        assert "protobufjs-7.6.5.tgz" in prompt and "protobufjs-7.6.6.tgz" in prompt
        assert "parent/node_modules/semver" in prompt and "6.3.2" in prompt
        assert "hasInstallScript" in prompt and "integrity" in prompt
        if mixed:
            assert "package.json" in prompt and "^7.6.6" in prompt
    repo.get_commit.assert_called_once_with(HEAD)
    pr.create_review.assert_called_once()
    posted = pr.create_review.call_args.kwargs
    assert posted["commit"] is repo.get_commit.return_value
    assert posted["event"] == "COMMENT"
    assert posted["body"].endswith(f"<!-- mira-score sha={HEAD} score={score} -->")


@pytest.mark.parametrize(
    "case",
    [
        "oversize",
        "missing_file",
        "missing_hunk",
        "excluded",
        "file_cap",
        "size_cap",
        "context",
        "partial_review",
        "skipped",
        "no_score",
        "model_error",
    ],
)
async def test_incomplete_review_never_scores(engine, github, case):
    provider, _, pr = github
    if case == "oversize":
        engine.config.review.max_file_size = MAX_DIFF_BYTES * 2
        provider.get_compare_diff.return_value = LOCK.replace("6.3.2", "x" * MAX_DIFF_BYTES)
    elif case == "missing_file":
        pr.changed_files = 2
    elif case == "missing_hunk":
        provider.get_compare_diff.return_value = LOCK.split("@@ -200")[0]
    elif case in {"excluded", "file_cap", "size_cap", "partial_review"}:
        pr.changed_files, pr.additions, pr.deletions = 2, 4, 4
        provider.get_compare_diff.return_value += MANIFEST
        if case == "excluded":
            engine.config.filter.exclude_patterns = ["package-lock.json"]
        elif case == "file_cap":
            engine.config.filter.max_files = 1
        elif case == "size_cap":
            engine.config.review.max_file_size = 100
    elif case == "context":
        engine.config.llm.max_context_tokens = 3000
    elif case == "skipped":
        engine.llm.review.return_value = _review(1, "incomplete")
    elif case == "no_score":
        engine.llm.walkthrough.return_value = '{"summary":"Bump","confidence_score":{}}'
    elif case == "model_error":
        engine.llm.review.side_effect = RuntimeError("offline")
    result = await engine.review_pr(URL)
    assert result.formal_review_score is None
    assert provider.finish_check_run.await_args.args[2] in {"failure", "neutral"}
    body = pr.create_review.call_args.kwargs["body"]
    assert body.endswith(f"<!-- mira-score sha={HEAD} score=none -->")
    if case in {
        "oversize",
        "missing_hunk",
        "missing_file",
        "excluded",
        "file_cap",
        "size_cap",
        "context",
    }:
        engine.llm.review.assert_not_called()
        engine.llm.walkthrough.assert_not_called()
