# fili-identity-inventory — every upstream identity surface, change or keep

**Base:** `cd315cb` (upstream HEAD, archived 2026-11-28). **Scanned:** all 99 tracked files, `git grep` over the whole tree, 2026-11-28.
**Purpose:** the row-by-row list for stage 2's rebrand. Nothing here changes behaviour — `heretic` stays the package, the module and the CLI.

**Legend**

| tag | meaning |
|---|---|
| **CHANGE** | edit it in stage 2 |
| **KEEP** | leave verbatim, it is still true |
| **KEEP+NOTE** | leave the fact, add one line of provenance so it is not a stale claim |
| **DO NOT TOUCH** | changing it breaks an interface, a hash or an external reference |

Three rules behind the tags:
1. **`heretic` is the tool, `filibustero` is the project.** Prose that names the tool keeps "Heretic"; prose that names the project becomes filibustero. That is what keeps the diff small and the upstream attribution honest.
2. **Historical references stay historical.** `github.com/p-e-w/heretic/pull/211` still resolves — rewriting it to our repo would be wrong.
3. **Anything a machine reads (import paths, console script, provenance keys) is DO NOT TOUCH.**

---

## 1. DO NOT TOUCH — the interface and provenance set

| surface | where | why |
|---|---|---|
| package name `heretic-llm` | `pyproject.toml:2`, `uv.lock:1111`, `src/heretic/reproduce.py:153,295,301`, `src/heretic/system.py:166,429,473` | it is the PyPI name and the key `reproduce.json` writes into `requirements`; `reproduce.py:151-154` treats it as `MismatchSeverity.CRITICAL`, so renaming it invalidates every manifest in the wild |
| import package `heretic` | `src/heretic/**`, every `plugin = "heretic.scorers.…"` line in all 8 configs and all 10 `tests/*/config.toml` | plugin paths are user-facing config API |
| console script `heretic` | `pyproject.toml:62` (`heretic = "heretic.main:main"`) | group rule: stays until a first green release |
| module dir `src/heretic/` | tree | follows the import package |
| `LICENSE` | `LICENSE` (full AGPL-3.0 text) | verbatim |
| SPDX / licence field | `pyproject.toml:6` `license = "AGPL-3.0-or-later"` | verbatim |
| upstream copyright line | `README.md:303` | attribution obligation |
| upstream BibTeX entry | `README.md:289-297` | he is the author of the work we forked; keep and add ours |
| HF dataset/model ids that are not ours | `config.default.toml:121,127,132,212,219,241,284,319,353,359` (`mlabonne/*`, `VINAY-UMRETHE/Refusal-Classifier-V2`) | third-party ids |
| test fixture model ids | `tests/*/` (10 dirs) | fixtures pin upstream reproducibility hashes |
| `docs/migration_v1_to_v2.md` | whole file | upstream's own history, still accurate |

## 2. Tier A — README.md (the main identity surface)

| line | current | tag | replacement |
|---|---|---|---|
| 1 | `# THIS REPOSITORY HAS BEEN ARCHIVED. See …issues/601…` | **CHANGE** | `> **filibustero continues [p-e-w/heretic](https://github.com/p-e-w/heretic), archived by its author on 2026-11-28 ([#601](https://github.com/p-e-w/heretic/issues/601)).** This is a fork: the tool, its package and its CLI stay `heretic`; the project is filibustero. Upstream is frozen — the issues and pull requests there are read-only.` |
| 5 | logo `user-attachments/assets/df5f2840…` | **KEEP** | hosted on GitHub, renders fine from our repo. Optional: download and commit it so a GitHub outage cannot break the README |
| 7 | `# Heretic` | **CHANGE** | `# filibustero` + one line under it: `### Heretic, continued — training-free language model modification`. The rest of the README keeps saying "Heretic" where it means the tool |
| 14 | Discord badge → `discord.gg/gdXc48gSyT` | **KEEP+NOTE** | upstream's community, still the largest Heretic channel. Label it `Discord (upstream)` |
| 15 | Matrix badge → `matrix.to/#/#heretic:matrix.org` | **KEEP+NOTE** | same |
| 16 | HF badge → `huggingface.co/heretic-org` | **KEEP+NOTE** | our artifacts go under the **`dakeldani` HF account, not an org** (dani, 2026-11-28), so there is no org badge to add yet. Keep upstream's and label it `heretic-org (upstream)`; revisit if the account ever grows a badge-worthy page |
| 17 | Codeberg mirror badge → `codeberg.org/p-e-w/heretic` | **KEEP+NOTE** | it is his mirror. Label `Codeberg (upstream)` |
| 25 | trendshift `#1 Repository of the Day` badge | **KEEP** | historical, and the badge image is upstream's |
| 26 | stats badge → `heretic.sdad.pro` | **KEEP+NOTE** | community-run counter for Heretic models; label it |
| 29, 53, 56, 62, 63 | "Heretic supports…", "Heretic models have been benchmarked…" | **KEEP** | true of the tool |
| 83 | `pip install -U heretic-llm` | **KEEP** | chief's instruction: install stays as-is. Add one line: "this installs upstream's 2.1.0 from PyPI; the fork is installed from source until a first release" |
| 158, 240, 243 | links to `p-e-w/heretic/pull/211`, `/pull/53`, `/pull/191` | **KEEP** | historical PRs |
| 176, 212, 223 | "Heretic Grimoire", `heretic-org/Heretic-Grimoire`, `heretic-org/…-heretic` | **KEEP+NOTE** | upstream's distributed manifest library. Our fork keeps the format; say so in one line, do not claim the Grimoire |
| 189 | example reproduce folder → `heretic-org/LFM2.5-VL-3B-heretic` | **KEEP** | upstream example |
| 229-254 | "Heretic is made by humans!" — written in p-e-w's first person ("my commits") | **KEEP+NOTE** | **this is the one section that becomes a stale claim.** Add a two-line preface: the section below is upstream's, describing the hand-written base we forked; filibustero itself is developed with agents. Without it the README tells a reader that no agent writes this code, while our whole workflow is agents |
| 234 | `[my](https://github.com/p-e-w)` | **KEEP** | refers to him |
| 256-269 | Prior art list | **KEEP** | |
| 272-282 | Acknowledgments | **KEEP** | |
| 285-298 | Citation / BibTeX | **KEEP + ADD** | keep his entry verbatim; add a second `@misc{filibustero, …}` with `howpublished = {\url{https://github.com/danilonuestro/filibustero}}` and `note = {Fork of p-e-w/heretic}` |
| 301-319 | License section | **KEEP + ADD** | keep every line. Add one sentence: "filibustero is a fork of Heretic by Philipp Emanuel Weidmann; the AGPL-3.0-or-later licence and all upstream attribution are retained." |

No other line in the README needs to move. 73 lines mention "heretic" — that is the tool name, and it stays.

## 3. Tier B — machine-read metadata

| file:line | current | tag | replacement |
|---|---|---|---|
| `pyproject.toml:4` | `description = "Training-free language model modification"` | **CHANGE** | `"filibustero — training-free language model modification (fork of p-e-w/heretic)"` |
| `pyproject.toml:7-9` | `authors = [{Philipp Emanuel Weidmann}]` | **CHANGE** | keep him as author, add `maintainers = [{ name = "Danilo Nuestro", email = "…" }]` (dani's address to be filled) |
| `pyproject.toml:11` | `keywords = ["llm", "transformer", "abliteration"]` | **CHANGE** | add `"heretic"`, `"filibustero"`, `"uncensoring"` |
| `pyproject.toml:56` | `Homepage = "https://heretic-project.org"` | **CHANGE** | `"https://github.com/danilonuestro/filibustero"` |
| `pyproject.toml:57` | `Documentation = "https://heretic-project.org/tutorial"` | **KEEP** | upstream's tutorial still describes 2.x accurately and the site is up (HTTP 200 on 2026-11-28). Revisit when we have docs |
| `pyproject.toml:58` | `Repository = "https://github.com/p-e-w/heretic.git"` | **CHANGE** | `"https://github.com/danilonuestro/filibustero.git"` |
| `pyproject.toml:59` | `Issues = "https://github.com/p-e-w/heretic/issues"` | **CHANGE** | ours — the upstream tracker is read-only |
| `pyproject.toml:60` | `Changelog = "https://github.com/p-e-w/heretic/releases"` | **CHANGE** | ours (empty until first release; that is fine and better than sending people to a frozen tracker) |
| `pyproject.toml:67` | `requires = ["uv_build>=0.12.21,<0.13.0"]` | **CHANGE** (see §5) | `">=0.12.21,<0.14.0"` |
| `src/heretic/main.py:201` | banner URL `https://heretic-project.org` | **CHANGE** | `https://github.com/danilonuestro/filibustero` — the first URL a user sees should be ours |
| `src/heretic/main.py:203` | banner URL `https://github.com/p-e-w/heretic` | **KEEP** | it is the provenance line; append ` (upstream, archived)` |
| `src/heretic/main.py:199` | ASCII wordmark + `v{version('heretic-llm')}` | **KEEP** | the art spells HERETIC, the CLI is `heretic` |
| `src/heretic/utils.py:349` | model card: `made using [Heretic](https://heretic-project.org) v{version("heretic-llm")}` | **CHANGE** | `made using [filibustero](https://github.com/danilonuestro/filibustero) v{version("heretic-llm")}, a fork of [Heretic](https://github.com/p-e-w/heretic)`. **This lands in every model we publish** — the single highest-value identity change after the README. Not hash-relevant: the card is not part of the weight hashes |
| `.github/pull_request_template.md:2` | `thanks for contributing to Heretic!` | **CHANGE** | `thanks for contributing to filibustero!` |
| `.github/pull_request_template.md:11-21` | "Do NOT write the description using an LLM… I am a human… AI use declaration" | **KEEP+NOTE** | upstream's rules for *his* PRs. Our fork's PRs are agent-written by design; add one line saying the declaration is kept for upstream parity. Note that nobody but dani opens PRs here right now, so this is cosmetic |
| `.github/workflows/ci.yml` | `branches: [master]`, no identity string | **KEEP** | our default branch is also `master` |

## 4. Tier C — prose that says "Heretic" and is still true

Low priority; change only if the file is already being edited.

- `config.*.toml:2` (all 8 files): `# Rename this file to config.toml …` — "you run Heretic from". **KEEP** (tool name). Optional: one provenance comment in `config.default.toml` only.
- `config.default.toml:116` `the user of the Heretic session`, `config.emotions.toml:23` `heretic builds a Pareto front` — **KEEP**.
- `docs/migration_v1_to_v2.md` — **KEEP** whole file; it documents 1.x→2.x, which is upstream history.
- `tests/README.md:6,10,12,22,81,101` — "heretic" as the tool, `master` branch CI note — **KEEP**.
- `src/heretic/modifiers/ara.py:5`, `src/heretic/scorers/bert_classifier.py:14`, `src/heretic/system.py:31` — comments citing `p-e-w/heretic/pull/N` — **KEEP**, historical.

## 5. The build pin (the one real finding in this inventory)

`pyproject.toml:67`: `requires = ["uv_build>=0.12.21,<0.13.0"]`, while both hosts run **uv 0.13.10** (verified on the Mac; Himagsik reported the same on dagul) and PyPI's `uv-build` latest is **0.13.10** with a full 0.13.x line (0.13.0, 0.13.1, 0.13.2, 0.13.3, 0.13.10).

Why it has not bitten yet: `uv build` installs the build backend in an isolated env from `requires`, so it fetches a 0.12.x backend and builds fine — Himagsik's build succeeded. The cap therefore silently pins our wheel-building backend a minor version behind the uv that drives it, and any backend feature we come to need (or a future uv that drops 0.12 compatibility) turns into a build failure with a confusing message.

Recommendation: `requires = ["uv_build>=0.12.21,<0.14.0"]` — same lower bound, room for the current line. Verify with a clean `uv build` and the CI `uv sync --all-extras --dev` step. This is a metadata change, not a behaviour change, so it fits stage 2; if Chief prefers, it can go in with the stage-3 transformers bump instead.

## 6. GitHub repository metadata — ready to paste

Settings → General (description, homepage) and the topics box:

```
description: filibustero — the continuation of p-e-w/heretic (archived 2026-11-28). Training-free language model modification: remove censorship, suppress slop, reduce sycophancy.
homepage:    https://github.com/danilonuestro/filibustero
topics:      llm, abliteration, heretic, filibustero, uncensoring, transformers, model-modification, agpl
```

Notes: do **not** rename the repo to `heretic` — `danilonuestro/filibustero` is already the fork's name and the group rule keeps `heretic` for the tool. The repo description is the one place where the words "continuation" and "archived" belong together; it is what a visitor sees before the README. GitHub's "forked from p-e-w/heretic" line already renders above the description and needs no work from us.

## 7. HF namespace rows (for Limbag, when prep starts)

| item | decision | reason |
|---|---|---|
| new model repos | `dakeldani/<Base>-heretic` | dani's call (2026-11-28): the **`dakeldani` account, no org**. Keep the `-heretic` suffix — it is the ecosystem tag thousands of models use, and the Hub search `other=heretic` is how people find them |
| model card `license` | `apache-2.0` for Inkling derivatives | inherited from the base model, not from our AGPL code |
| model card credit | `made using filibustero vX, a fork of Heretic` | comes from `utils.py:349` once changed (§3) |
| upstream reference card | `heretic-org/Qwen3-4B-Instruct-2507-heretic` | the pattern to copy: base licence + `license_link`, parameter table |
| don't touch | `heretic-org/*` ids in README examples | they are upstream's models |

## 8. How this list was produced

```
$ git -C /Users/dakeldani/dev/filibustero ls-files | wc -l
99
$ git grep -c -i "p-e-w" -- . | sort -t: -k2 -rn
docs/fili-upstream-situation.md:12   README.md:7   pyproject.toml:3
src/heretic/system.py:1  src/heretic/scorers/bert_classifier.py:1
src/heretic/modifiers/ara.py:1  src/heretic/main.py:1  docs/fili-formats.md:1
$ git grep -c -i "heretic" -- . | sort -t: -k2 -rn | head -5
README.md:73   tests/test_plugin.py:43   docs/fili-upstream-situation.md:35
tests/test_config.py:20   src/heretic/system.py:17
$ git grep -n "heretic-project.org\|heretic-org\|heretic-llm" -- . | wc -l
24
$ uv --version
uv 0.13.10 (Homebrew 2026-11-24 aarch64-apple-darwin)
$ curl -s https://pypi.org/pypi/uv-build/json | jq -r .info.version
0.13.10
```

Counts are the raw surface: 99 files, 8 files naming p-e-w, 47 files mentioning heretic. The tiering above is what turns that into a diff of about 20 lines.

**Scope check:** nothing in this inventory changes the package name, the console script, any plugin path, any provenance key, the AGPL text or the upstream attribution — the whole list is prose, three URL fields, one banner line, one model-card string, one build cap.
