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
