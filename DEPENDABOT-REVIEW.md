# Dependabot lockfile review (fork only)

## Scope and proof

A GitHub PR from the Dependabot app account (login, Bot type and numeric ID), in the same repository on `dependabot/npm_and_yarn/…`, uses a full comparison pinned to the PR's base and head commits. This applies on subsequent rounds as well. A branch name, title, webhook sender or author string alone cannot opt in. No changes to author policy, indexing or merge eligibility.

Only the built-in exclusions for `package-lock.json`, `pnpm-lock.yaml` and `yarn.lock` are relaxed, including nested workspaces. Explicit `filter.exclude_patterns`, binary/generated/deleted files and other existing filters still apply. No package install or registry lookup is needed to read the patch.

The whole comparison must fit 64 KiB of UTF-8 plus the existing file-count, per-file and total diff limits. Selected paths must be unique, have actual changes, and match GitHub's file, addition and deletion totals. One review chunk keeps the complete manifest, lock and any source changes together. Both model prompts must fit the configured context with response space reserved. The walkthrough scorer sees the actual diff, not just headers. Missing coverage, a partial `review-rest`, truncated input, failed passes, invalid model output or no explicit score cannot authorize a merge. No clean-review score uplift. Inspect the formal review, not chat or an in-progress walkthrough.

## Controlled activation and backlog replay

1. Keep the fork PR separate from rollout. After fork checks, Mira review and runner merge, the authorized operator records the current release and config, verifies the merged revision and checks for explicit lockfile exclusions. Do not silently change filters. Schedule activation only with separate authorization and no in-flight reviews. Verify the running revision and health; merge alone is not activation.
2. Select one still-open lock-only candidate. Re-read the head, current CI, holds, latest formal review and in-flight work. Skip a moved, held, already scored, active or superseded head. Prefer a natural event; otherwise use one authorized `@mira review` for the full PR. Do not use `review-rest` to assemble a score from separate partial passes.
3. Verify changed packages and versions in the walkthrough, all changed paths reviewed, and a formal `mira-pm[bot]` review with `commit_id` and `mira-score` SHA both equal to the current 40-character head. A low score is a real finding, not a reason to reroll. If coverage is incomplete or the marker is missing, stop replay, investigate the reason and leave the gate closed. A genuinely oversized update needs a smaller complete update. On regression, pause replay and request authorized restoration of the recorded release.
4. Only after the canary, re-inventory the **current** unscored heads and repeat one at a time, checking for concurrent reviews or rebases before each. Record PR, head, review ID, score or withholding reason and remaining checks. Do not replay every Dependabot PR indiscriminately. Leave eligibility to the runner: latest exact-head 4–5/5, green required checks, all project gates and no holds. No manual merge or gate override.

Local regression: `uv run pytest tests/test_dependabot_review.py tests/test_sha_pinned_score.py`. GitHub and model boundaries in these tests are fixtures; they neither publish reviews nor establish live scores.
