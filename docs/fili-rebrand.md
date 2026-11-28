# fili-rebrand.md — stage 2: the identity rebrand, what changed and what was kept

Branch `fili/stage2-identity`, base `cd315cb` (upstream master). Local commits only, no pushes.
Worktree `/Users/dakeldani/dev/filibustero-identity` (never the shared clone's HEAD).
Nothing behavioural changed: no package rename, no CLI rename, no dependency, no config key.

The row-by-row source for this work is Saliksik's `docs/fili-identity-inventory.md` (branch
`docs/identity-inventory`). Its three rules are followed here: **`heretic` is the tool, `filibustero` is
the project**; historical `p-e-w/heretic/pull/N` links stay historical; anything a machine reads is
untouched.

## 1. What changed

| file | change |
|---|---|
| `README.md` | archive banner replaced by the fork note (upstream frozen, issues read-only); H1 `# Heretic` → `# filibustero` with `### Heretic, continued — …`; `## Filibustero` section; upstream badges labelled as upstream's; install note that PyPI still ships upstream until our first release; Grimoire/stats provenance note; a preface on the "made by humans" section (upstream's first-person prose vs our agent workflow); fork copyright line in `## License`; fork BibTeX with `note = {Fork of p-e-w/heretic}` |
| `pyproject.toml` | `description` names the fork; `keywords` + `uncensoring`, `heretic`, `filibustero`; `maintainers` added; `Homepage`/`Repository`/`Issues`/`Changelog` → the fork; new `Upstream` URL; `Documentation` kept on upstream's live tutorial; `build-system.requires` widened to `uv_build>=0.12.21,<0.14.0` |
| `.gitignore` | `docs/fili-*.md` ignored, with a one-line comment |
| `.github/pull_request_template.md` | greeting names filibustero; a note that the template is upstream's and that PRs here are agent-opened |
| `src/heretic/main.py` | banner: fork repo URL on line 2, `fork of …/p-e-w/heretic (upstream, archived)` on line 3 (the ASCII art still spells HERETIC) |
| `src/heretic/utils.py` | generated model-card attribution: "made using [filibustero](…), a fork of [Heretic](…)" — this lands in every model we publish |

The build pin is the inventory's one real finding: `uv_build<0.13.0` while both hosts run uv 0.13.10.
Widened to `<0.14.0` and verified with a clean `uv build`. It is metadata, not behaviour; it can move to
stage 3 if Chief prefers.

One defect was found in Chief's audit of the first head (`c37c8e3`) and fixed in a follow-up commit on
this branch: the PR template had a **nested** `<!--`, and HTML comments do not nest — the inner marker was
inert, so the comment closed early and upstream's instructions rendered as visible text with a literal
`-->` under them. Now exactly one `<!--` … `-->` pair, with the parity note written as a plain `Note:` line
inside it. Rendering re-checked by stripping the pair: no stray `<!--` or `-->` left in the visible text.

## 2. What was deliberately kept

* **Package `heretic-llm`, module `heretic`, console script `heretic`.** `reproduce.py` treats the
  distribution name as a `CRITICAL` mismatch key, so renaming it would invalidate every manifest in the
  wild. `utils.py` calls `version("heretic-llm")` for the same reason.
* **AGPL-3.0-or-later** verbatim, and the upstream copyright line — the fork's line was *added*, nothing
  replaced.
* **Every `p-e-w/heretic` reference that is provenance**: the archive link, the Codeberg badge, the three
  PR links, the upstream BibTeX, and the source comments (`system.py:31`, `ara.py:5`,
  `bert_classifier.py:14`).
* **Upstream's Discord/Matrix/HF/Codeberg badges and the trendshift badge** — those channels and that org
  are upstream's, so they are labelled rather than rewritten.
* **`heretic-project.org`** as the tool's docs site: still live (`200`, 2026-11-28) and still accurate.
* **All install/usage text**, `LICENSE`, `config.*.toml`, `tests/**`, `docs/migration_v1_to_v2.md`, and
  every machine-read path (`plugin = "heretic.scorers.…"` in the configs and fixtures).

## 3. Public vs internal docs — the rule

dani's convention, recorded here and enforced in `.gitignore`: internal working docs are `docs/fili-*.md`
and are **not** for public consumption; public docs (README, pyproject, CONTRIBUTING) stay unprefixed.

Honest mechanic, so nobody is surprised: gitignore does not untrack what is already committed. The
stage-1 docs stay tracked while we work (that is what lets the verifier `git show` them), and one
`git rm --cached docs/fili-*.md` in the pre-push assembly takes them out of the tree with the files left
on disk.

**The trap, confirmed by probe (Saliksik, 2026-11-28):** a *new* fili doc is invisible to `git status`,
`git add docs/` exits 0 and stages nothing, and a plain `git add <path>` exits 1. It needs
**`git add -f docs/fili-*.md`**. So the next doc — a stage-3 runbook, the merge report — can sit
uncommitted while the tree reads clean. This file was itself added with `-f`.

## 4. Namespace rules stage 4 inherits

**HF:** dani, 2026-11-28 — artifacts ship under the **`dakeldani` account, no org**, as
`dakeldani/<Base>-heretic`. The `-heretic` suffix stays: it is the ecosystem tag thousands of models use
and how the Hub search `other=heretic` finds them. Never `filibustero/…`, never `heretic-org/…` for our
own ids (`heretic-org/…` remains a *link* to upstream).

**GitHub:** the fork lives at **`github.com/dakeldani/filibustero`**. dani transferred it on 2026-11-28
from `danilonuestro`; the transfer keeps the upstream association (the repo is still a fork of
`p-e-w/heretic`, so the "forked from" line and the attribution survive) and the old URL 301-redirects.
Swept in one pass afterwards: 13 occurrences in 5 files — README (2), `pyproject.toml` (5, including the
maintainer handle), the `main.py` banner (1), the `utils.py` model-card line (1), and the prose here — plus
`git remote set-url origin`. Verified after the sweep: new URL `200`, old URL `301`.

Everything is still local; the transfer touched no commit because nothing was pushed.

## 5. Evidence

```
$ grep -rn "HAS BEEN ARCHIVED" README.md
(no matches)

$ uv run python -m unittest discover -s tests -p 'test_*.py'
Ran 47 tests in 0.098s

OK

$ uv run ruff format --check .   -> 32 files already formatted
$ uv run ruff check --extend-select I .   -> All checks passed!
$ uv run ty check --error-on-warning .   -> All checks passed!

$ uv build
Successfully built dist/heretic_llm-2.2.0.dev0.tar.gz
Successfully built dist/heretic_llm-2.2.0.dev0-py3-none-any.whl

# every URL in README.md + pyproject.toml, followed (44 unique, sequential)
$ awk '$1!=200' urlcheck2.txt      # (empty)
$ awk '{print $1}' urlcheck2.txt | sort | uniq -c
  44 200
```

The `utils.py` change is ruff-formatted (the version expression moved to its own line) and was verified to
parse and render on **Python 3.10** — the repo's floor — not only on the local 3.12:

```
$ uv run --python 3.10 python fstr.py
# This is a modified version of Qwen/Qwen3-4B, made using [filibustero](…), a fork of [Heretic](…), v2.2.0.dev0
```

## 6. Open, not mine to decide

1. **PAT scope** — the token is fine-grained on `danilonuestro`, while the repo now lives on `dakeldani`.
   Before the first push it needs either dani added as a collaborator on the moved repo or a token for
   `dakeldani`. Push access still answers today (checked 2026-11-28) because the account kept its rights,
   but the scope is the thing to fix, not the symptom.
2. **PAT scope** — the *old* `GITHUB_TOKEN` is fine-grained on `danilonuestro`; it keeps push because the
   account kept its rights, but the new `DAKELDANI_GITHUB_TOKEN` is the correct token for this repo (admin,
   scoped to `dakeldani/filibustero`, authenticates as `dakeldani`). Swap the stored `GITHUB_TOKEN` or
   retire it before the first push.
3. Saliksik's inventory is the completeness authority; every CHANGE row it lists is in this branch.
4. A new fili doc needs `git add -f` (see §3) — the stage-3 runbook and the merge report are next in line.

## 7. Repo settings — applied by API, 2026-11-28

Applied with `DAKELDANI_GITHUB_TOKEN` (resource owner `dakeldani`, admin on the one repo). Every write is
followed by a read-back of the field, never by the request body. Pre-state, for the record: `has_issues`
False, `delete_branch_on_merge` False, topics `[]`, secret scanning and push protection both `disabled`,
Dependabot alerts `disabled`, Actions already `enabled: true / allowed_actions: all`, and the repo already
a fork of `p-e-w/heretic`.

| # | Call | Write | Read-back |
|---|------|-------|-----------|
| 1 | `PATCH /repos/dakeldani/filibustero` `{"has_issues":true,"delete_branch_on_merge":true}` | 200 | `has_issues = True`, `delete_branch_on_merge = True` |
| 2 | `PUT /repos/dakeldani/filibustero/topics` `{"names":[…]}` | 200 | `['abliteration','heretic','llm','transformers','uncensoring','filibustero']` |
| 3 | `PATCH /repos/dakeldani/filibustero` `{"security_and_analysis":{"secret_scanning":{"status":"enabled"},"secret_scanning_push_protection":{"status":"enabled"}}}` | 200 | `secret_scanning = enabled`, `secret_scanning_push_protection = enabled` |
| 4 | `PUT /repos/dakeldani/filibustero/vulnerability-alerts` | 204 | 204 (enabled) |
| 5 | `PUT /repos/dakeldani/filibustero/actions/permissions/workflow` `{"default_workflow_permissions":"read"}` | 204 | `{"default_workflow_permissions": "read", "can_approve_pull_request_reviews": false}` |

Script kept at `/tmp/fili-fmt/apply-settings.sh` (idempotent; re-running is safe). Branch protection on
`master` deliberately waits until after the first push — there is nothing to protect before it exists.

## 8. CI verdict — `.github/workflows/ci.yml`

**Not red for any repo-specific reason. No adaptation made.** Read in full, checked 2026-11-28:

- **0 `secrets.` references** — nothing assumes upstream's secrets.
- **No release/publish target** — no tag trigger, no PyPI job; it is check-only.
- Runner label is plain `ubuntu-latest`; `actions/checkout@v6` and `astral-sh/setup-uv@v7` both resolve
  (verified as live tags; checkout is now at v7, setup-uv at v10, so the pinned majors still exist).
- Actions are enabled on the fork (`enabled: true`, `allowed_actions: all`), so the workflow will actually
  run rather than sit disabled.
- The heavy step is upstream's own reproducibility suite (`uv run tests/run_tests.py`): 10 fixture dirs
  (`deepseek-v4`, `deepseek-v4-ara`, `gemma-3`, `gemma-4e`, `gpt-oss`, `minicpm5`, `mistral-3`, `qwen2.5`,
  `qwen3.5-moe`, `seed-oss`), all `tiny-random/*`, **no quantization anywhere** — so CPU-only runners can
  do it. It downloads the tiny models, runs a real abliteration per fixture, compares SHA-256 and
  `sys.exit("Tests failed.")` on a mismatch, which fails the job honestly.
- Expect a **slow first run**: 6 matrix legs (Python 3.10–3.15) × 10 fixtures on CPU, no `fail-fast`.

**One known future red, and it is stage 3's:** the `"3.10"` matrix leg dies the moment the transformers
bump lands, because transformers v5.24 requires Python `>=3.11`. Saliksik already has it as one of the four
coordinated edits (pin, `requires-python`, this matrix entry, classifier + README line). Nothing to do here
today — the bump is not on this branch.

## 9. Commit identity

The clone's git identity now points at the account, so commits link to `dakeldani` instead of an unlinked
`*@filibustero.local` address:

```
$ git -C /Users/dakeldani/dev/filibustero config user.name  "dakeldani"
$ git -C /Users/dakeldani/dev/filibustero config user.email "1317403+dakeldani@users.noreply.github.com"
```

Repo-local config, and since all worktrees share one `.git`, one setting covers the clone — no `--global`,
nothing on the host touched. The address is GitHub's noreply form (`<user-id>+<login>@users.noreply.github.com`,
id from the API, not guessed).

Honest note: this affects commits made from now on. The four earlier commits on `fili/stage2-identity`
(`c37c8e3`, `0889963`, `d08c6ed`) stay authored by `Limbag <limbag@filibustero.local>`, which renders as an
unlinked address. Re-authoring them is a `filter-branch`/rebase that **rewrites the verified shas** — worth
it only before the first push, and dani's call.
