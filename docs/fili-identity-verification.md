# fili-identity-verification — stage 2 rebrand, independent pass

**Verifier:** Saliksik (did not write the README). **Branch verified:** `fili/stage2-identity` at **`c37c8e3`**, clean tree at the time of the check.
**Also verified:** the uncommitted `.github/pull_request_template.md` fix present in the working tree at 13:2x (head unchanged at `c37c8e3` while the fix sat unstaged).
**Checked against:** `docs/fili-identity-inventory.md` (this branch), row by row. **Date:** 2026-11-28.

## Verdict

**PASS**, with **one open deviation** that is forward-looking (`.gitignore`, §2) and **one defect that was real and is now fixed** (PR-template comments, §3). No broken link, no lost attribution, no behaviour change, no name change.

## 1. Checks that passed

| # | check | command | result |
|---|---|---|---|
| 1 | unit tests | `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'` | `Ran 47 tests in 0.109s` / `OK` |
| 2 | formatting / lint / types | `ruff format --check .` · `ruff check --extend-select I .` · `ty check` | `32 files already formatted` · `All checks passed!` · `All checks passed!` |
| 3 | repo's Python floor still parses | `cpython-3.10 -m py_compile src/heretic/utils.py src/heretic/main.py` | clean on Python 3.10.22 — the multi-line f-string in the card template is valid below 3.12 |
| 4 | licence untouched | `git diff --stat cd315cb HEAD -- LICENSE` | empty (byte-identical) |
| 5 | AGPL text + upstream attribution intact | `git grep` on `LICENSE`, `README.md` | AGPL text present; `Copyright © 2025-2026 Philipp Emanuel Weidmann + contributors` present; upstream `@misc{heretic}` BibTeX present and unedited; a fork entry was **added** |
| 6 | no stale archive banner | `git grep -n "HAS BEEN ARCHIVED"` | only in docs prose; README line 1 replaced by the fork note |
| 7 | package / module / CLI names | `git grep -n '^name = "heretic-llm"\|^heretic = ' pyproject.toml` | `name = "heretic-llm"` line 2, `heretic = "heretic.main:main"` line 70 — untouched |
| 8 | provenance keys | `git grep heretic-llm src/heretic/reproduce.py` | lines 153, 295, 301 untouched — `reproduce.json` manifests in the wild stay valid |
| 9 | every link resolves | 44 unique URLs extracted from `README.md` + `pyproject.toml`, each followed with `curl -L` | 44 × `200` |
| 10 | metadata still builds | `uv build` | sdist + wheel built; `METADATA` carries `Summary: filibustero — …`, `Maintainer: Danilo Nuestro`, `License-Expression: AGPL-3.0-or-later`, and the six `Project-URL` rows including the custom `Upstream` key |
| 11 | model card still renders | `get_readme_intro(...)` with mock settings | `# This is a decensored version of […], made using [filibustero](…), a fork of [Heretic](…)` |
| 12 | identity content, line by line | read of the full diff | fork note (upstream frozen, issues read-only), H1 `# filibustero`, `### Heretic, continued`, upstream channel sub-line, `## Filibustero` block, PyPI-still-upstream install note, Grimoire/stats provenance, "made by humans" preface, fork copyright + BibTeX — all present, all accurate |

Two independent confirmations worth recording: the `uv_build` cap was widened to `>=0.12.21,<0.14.0` (inventory §5), and `docs/fili-rebrand.md`'s own evidence block matches reality (its 44-URL count and 47-test result reproduce exactly).

## 2. Open deviation — `.gitignore:32` makes new `docs/fili-*.md` invisible

```
$ printf 'x\n' > docs/fili-probe3.md          # with the branch's .gitignore in place
$ git status --short
 M .gitignore                                  # <- the new doc does NOT appear
$ git add docs/ ; echo $?
0                                              # <- exit 0, silently skipped
$ git diff --cached --name-only
                                               # (empty)
$ git add docs/fili-probe3.md ; echo $?
The following paths are ignored by one of your .gitignore files: …
hint: Use -f if you really want to add them.
1                                              # <- explicit path add fails
$ git add -f docs/fili-probe3.md               # <- the only thing that works
```

**Impact.** `docs/fili-rebrand.md` is tracked (verified in `git ls-files`), so *this* branch is correct. The risk is forward-looking: the next fili doc — a stage-3 runbook, the merge report — is invisible to `git status`, skipped by a directory `git add`, and refuses an explicit `git add` without `-f`. A verifier or Chief doing a "clean tree" check reads a tree that is clean while a doc sits uncommitted on disk.

**Two things to fix, both one line:**

1. `docs/fili-rebrand.md` §3 says the rebrand doc was "added explicitly so the verifier can read it off the branch". Say `git add -f` explicitly — a plain `git add <path>` exits 1 on an ignored file.
2. Choose one: keep the rule and note in §3 that new fili docs need `-f` and never show in `git status`; or drop the ignore rule. Keeping it is defensible (the docs are internal), the footgun is the silent half.

Not a deviation: `gitignore` does not untrack the three stage-1 docs, and Limbag's §3 says so correctly.

## 3. Defect found and fixed — nested HTML comments in the PR template

On `c37c8e3` the file was:

```
1  <!--
4  <!--
7  -->
```

HTML comments do not nest, so the comment closed at the first `-->` (line 7). Upstream's contributor instructions (lines 9-16) rendered as visible body text, and the second `-->` (line 17) showed up literally in every new PR. Found here independently, and separately by Chief.

The working-tree fix is correct and minimal — the inner delimiter pair is gone, leaving exactly one pair:

```
$ grep -c '<!--' .github/pull_request_template.md   -> 1
$ grep -c -- '-->' .github/pull_request_template.md -> 1
1:<!--   15:-->
```

The whole guidance block is hidden again, which is upstream's intent, and nothing renders stray. **Re-verify this one file once the fix is committed** — everything else on the branch stands as verified at `c37c8e3`.

## 4. Observation, not a deviation

After the rebrand, `README.md` no longer links `heretic-project.org` at all (count: 0). Upstream's tutorial is still live and still accurate for 2.x, and it is the only real documentation that exists — `pyproject.toml` keeps it under `Documentation` with a comment, but a README reader has no path to it. One line in the `## Filibustero` block ("docs: <https://heretic-project.org/tutorial> — upstream's, accurate for the fork") would close that. Limbag's call.

## 5. Scope statement

I verified text, links, metadata, the build, the tests and the licence surface. I did **not** re-verify upstream's own claims inside the inherited README (that is stage 1's `docs/fili-upstream-situation.md`), and I did not run the reproducibility suite (needs a GPU, stage 1 recorded it as a separate entry point).

---

# Addendum — verification extension: the fix head and the URL sweep

**Verifier:** Saliksik. **Heads verified:** `0889963` (template fix), then `d08c6ed` (owner sweep on top). **Date:** 2026-11-28.

Both stage-2 findings are now closed, and both fixes are verified on the record.

## A.1 The template defect is fixed (0889963)

```
$ git diff --stat c37c8e3 0889963
 .github/pull_request_template.md | 4 +---
 docs/fili-rebrand.md             | 6 ++++++
$ grep -c '<!--' .github/pull_request_template.md   -> 1
$ grep -c -- '-->' .github/pull_request_template.md -> 1
$ python3  # strip the single comment pair, assert on what is left
stray '-->' visible: False
stray '<!--' visible: False
--- first visible lines ---
### AI use declaration
Check *either* of the following:
- [ ] I wrote the code in this PR entirely by myself. …
```

Exactly one delimiter pair, the guidance block is hidden again, nothing renders stray. The parity note survives as a plain `Note:` line inside the comment.

## A.2 The `git add -f` trap is recorded (§3 of the rebrand doc)

The rebrand doc now carries the confirmed mechanic — invisible to `git status`, `git add docs/` exits 0 and stages nothing, a plain `git add <path>` exits 1, needs `-f` — and names the next docs at risk (the stage-3 runbook, the merge report). Recorded, not just known.

## A.3 The owner sweep is complete and exact (d08c6ed)

```
$ git diff --stat 0889963 d08c6ed
 README.md | 6 ++++--   docs/fili-rebrand.md | 32 ++++++++++----------   pyproject.toml | 10 +++---
 src/heretic/main.py | 2 +-   src/heretic/utils.py | 2 +-
$ git grep -c "dakeldani" -- .        -> 16 occurrences, 5 files, no strays
$ git grep -n "danilonuestro" -- .    -> 2, both deliberate prose about the transfer
$ git remote -v                       -> origin https://github.com/dakeldani/filibustero.git
$ curl -s -o /dev/null -w '%{http_code}' https://github.com/danilonuestro/filibustero
301   -> https://github.com/dakeldani/filibustero
```

The sweep also adopted the README documentation line, which closes my §4 observation: `heretic-project.org/tutorial` is linked again.

## A.4 Everything else re-run on the new head — all green

| check | result |
|---|---|
| 47 unit tests | `Ran 47 tests in 0.117s` / `OK` |
| ruff format / ruff check / ty | `32 files already formatted` · `All checks passed!` · `All checks passed!` |
| all 44 URLs in README + pyproject | 44 × `200` |
| PR template untouched by the sweep | `git diff --stat 0889963 d08c6ed -- .github/pull_request_template.md` empty |
| upstream attribution intact | `p-e-w/heretic` 10× README, 2× pyproject, 1× banner |

**Verdict: stage 2 verified at `d08c6ed`.** Package, module, CLI name and every provenance key untouched; AGPL text and upstream attribution verbatim; identity surfaces correct; both findings closed. Nothing pushed.

---

# Merge pass to master — stage 3, mechanical

**Performed:** Saliksik, 2026-11-28, on worktree `/Users/dakeldani/dev/filibustero-master`. Base `cd315cb`. No content edits, no rebases, `--no-ff` throughout, local only.

| # | source branch | head merged | merge commit |
|---|---|---|---|
| 1 | `fili/stage1` | `9dfd6ea` | `1b2b251` |
| 2 | `fili/stage2-identity` | `eda5251` | `9995382` |
| 3 | `fili/inkling2` | `8785ab7` | `47a6602` |
| 4 | `docs/identity-inventory` | `2e78515` | `12d8ce8` |
| 5 | `fili/stage2-identity` (moved mid-pass) | `9a2d3e0` | `7d9c23d` |
| 6 | `docs/identity-inventory` (moved mid-pass) | `29d8575` | `c6c0ca6` |

Two branches advanced while the pass ran; both follow-up commits were merged the same way rather than cherry-picked, so nothing is squashed.

**One conflict, in `pyproject.toml` only** (stage2 vs inkling2, adjacent fields). Resolved by keeping both verified sides verbatim: stage2's `maintainers` and extended `keywords`, inkling2's `requires-python = ">=3.11"`. No third version invented. `README.md`, `src/heretic/main.py` and `src/heretic/utils.py` — the other files both branches touched — auto-merged with both sides present (checked: rebrand note, 3.11 line, `dakeldani/filibustero` URLs, banner, `get_cot_prefix_extension`, `rescore_top_trials_on_merged_models`).

**Union proof.** Every file touched by exactly one branch is byte-identical to that branch's head (19 files checked, including all four new tests and `fused_experts.py`). For the four shared files, `git diff <branch> master` shows only the other branch's edits.

**Proof on the merged tree:**

```
$ HF_HUB_OFFLINE=1 uv run --frozen python -m unittest discover -s tests -p 'test_*.py'
Ran 66 tests in 1.446s
OK
$ uv run --frozen ruff format --check .        -> 37 files already formatted
$ uv run --frozen ruff check --extend-select I . -> All checks passed!
$ uv run --frozen ty check --error-on-warning .  -> All checks passed!
$ uv build                                       -> heretic_llm-2.2.0.dev0.tar.gz + .whl
```

```
$ git log --oneline master
c6c0ca6 merge: docs/identity-inventory @29d8575 — verification record follow-up
7d9c23d merge: fili/stage2-identity @9a2d3e0 — README artifact-format limits section
12d8ce8 merge: docs/identity-inventory @2e78515 — identity inventory, verification record, Inkling support + checklist
47a6602 merge: fili/inkling2 @8785ab7 — inkling2_loop support, upstream #600/#501/#495, CoT block, runbook
1b2b251 merge: fili/stage1 @9dfd6ea — consolidated stage-1 docs
```

The fili docs stay tracked; the `git rm --cached` untrack pass is the separate pre-push step. Nothing pushed.

---

# Run-staging verification and merge — `fili/inkling2` (2026-11-28)

**Verifier:** Saliksik (did not write the scripts). **Branch moved twice during the pass:** `beef600` → `b7ecd5b` (PEFT-target fix + test) → `bbdba6f` (runbook). Each was merged at its then-current head.

**Verdict: PASS, with two deviations** — both in the unattended-run wiring, neither in the science.

Checked with commands, not by reading along:

| check | command | result |
|---|---|---|
| every flag is real | `heretic --help` grep | `--trial-index`, `--model-action`, `--save-directory`, `--export-strategy`, `--evaluate-model` all present; `--export-strategy {MERGE,ADAPTER}` |
| every config key is a real field with an accepted value | `Settings()` with `HERETIC_CONFIG_FILE=<staged config>` | loads clean: `dtypes ['bfloat16']`, `quantization NONE`, `device_map auto`, `30/10/3`, `seed 20261128`, `export_strategy MERGE`, `max_shard_size 5GB`, scorers `KeywordRate+KLDivergence`, modifier `ARA`, 5 CoT blocks incl. the Inkling one |
| paths exist on dagul | `ssh dagul` existence loop | clone, `.venv/bin/heretic`, model dir, rundir, config, scripts all `EXISTS`; clone at the branch head, clean |
| staged config is the branch's | `sha256sum` both sides | `38f115c57ba05452` on both |
| genuinely non-interactive | prompt-site audit of `main.py` | only **one** unguarded prompt reachable, see D1 |

**D1 (blocking on a retry) — `checkpoint_action` is unset.** `main.py:548-556`: if a checkpoint exists (aborted attempt, or a second run inside the window) and the setting is `None`, `questionary.select` blocks a watched run. Everything else is guarded: `n_additional_trials` (`:1100`) sits behind the "continue" *menu* choice and `--trial-index` skips the menu; `save_directory` (`:1262`) is covered by `--save-directory`; `repo_id`/`visibility`/reproducibility (`:1350`, `:1360`, `:1418`) are upload-only. **Fix: `checkpoint_action = "continue"`** (field `config.py:532`, accepts it — verified). `continue` resumes an interrupted study (`:931` runs the remaining trials) and re-enters a finished one; `restart` would delete the checkpoint and burn the trials already done.

**D2 (exit code) — `set -eu` without `pipefail`** in `01-run.sh`/`02-after.sh`. `exec … 2>&1 | tee log` returns tee's status, so a heretic crash exits 0 and the operator sees success. Verified both ways: `bash -c 'set -eu; exec false | tee /dev/null; echo exit=$?'` → `exit=0`; with `pipefail` the script aborts. Fix: `set -euo pipefail`.

**Merges** (same `--no-ff` discipline, base `d50f2ee`):

| source | head | merge commit |
|---|---|---|
| `fili/inkling2` | `b7ecd5b` | `1651d34` (amended message; it first said `beef600`, the head at read time) |
| `fili/inkling2` | `bbdba6f` | `c798856` |

Proof on the merged tree: `HF_HUB_OFFLINE=1` → `Ran 73 tests / OK`; `ruff format --check` → 39 files already formatted; `ruff check` and `ty --error-on-warning` → clean; `uv build` → sdist + wheel. All six staged files on master are byte-identical to the branch, and `docs/fili-inkling2/config.toml` matches dagul's copy by sha256.
