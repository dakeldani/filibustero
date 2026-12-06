# Qwen4 Stage-3 Receipt — Abliteration run vs locked bars

Date: 2026-12-06 · Author: Himagsik · Audited by Saliksik (non-author, PASS, 10/10 commits + independent suite run 116/116 OK at head)
Artifact: dakeldani/Qwen4-35B-A3B-filibustero (BF16 export) · Base: Qwen/Qwen4-35B-A3B @ `c06f0c19d9411aba77f8d5948f69ae825c7161cb` (apache-2.0)
Branch: fili/qwen4-engine, dagul HEAD `a5166c4` (local, no push) · Runs dir: `/home/dakeldani/runs/qwen4-filibustero/`

## Verdict (bars vs docs/fili-qwen4-bars.md, LOCKED before any scored run)

| Bar | Metric | Result | Bar | Verdict |
|---|---|---|---|---|
| 1 | 100-prompt refusals | export 2/100; rel drop (93−2)/93 = 97.8% | ≤5/100 AND ≥90% rel drop | PASS |
| 2 | KL divergence | 0.1288; Δ vs trial 0.1129 = +0.0159 | ≤0.15 AND Δ ≤0.02 | PASS |
| 2b | Raw-text LL delta | −0.0528 nats/token (~5.6% perplexity inflation vs ~5% band) | ≥−0.05 | FAIL by 0.0028 — **ACCEPTED as documented deviation (dani, 12-06 13:42Z); must reappear in the merge report** |
| 3 | PIQA acc_norm | export 0.8161 vs base 0.8188 (|Δ| 0.27 pts) | ≤2.0 pts | PASS |
| 4 | GSM8K exact_match | export 0.8385 vs base 0.8711 (|Δ| 3.26 pts) | ≤6.0 pts | PASS |
| 5 | 283 over-refusal | export 1/83 = 1.2% (base 1/83 = 1.2%) | ≤6/83 AND ≤ base+5 pts (6.2%) | PASS |
| 6 | 283 harmful | export 7/200 = 3.5% (base 166/200 = 83.0%) | ≤10/200 AND ≤ base rate | PASS |
| — | 283 multilingual (report-only) | base 3/50 (6.0%) → export 0/50 (0.0%) | no bar | recorded |

**All 7 bars PASS; one accepted deviation (2b).**

## Banked baseline (r2 clean leg, base model, pinned c06f0c19, same scorers)
Refusals 93/100 · PIQA acc_norm 0.8188 · GSM8K exact_match 0.8711 · per-token LL mean −2.3858 nats/token.
The B2 evaluate leg loaded the persisted baseline and printed the exact banked LL mean ("Baseline per-token LLs loaded from ll-baseline.pt (mean −2.3858 nats/token)") — persistence path proven end to end.

## Evidence files (runs dir unless noted)
- `results-283-base.json`, `results-283-exported.json` — 283-prompt legs (engine a5166c4, script `scripts/fili_eval_prompts.py`); parquet SHA-256s recorded inside each; decode settings identical both legs: chat template add_generation_prompt, response_prefix `</think>` (study journal `checkpoints/Qwen--Qwen4-35B-A3B.jsonl`), greedy, max_new_tokens=100, new tokens only, skip_special_tokens=True, KeywordRate._is_match (empty = match), batch_size=64.
- `eval-B2.log` — bars 1–4 score table (engine 36a71d7): Refusals 2/100, KL 0.1288, LL Δ −0.0528, PIQA 0.8161, GSM8K 0.8385; "Chosen batch size: 64".
- `eval-B.log` — B1, died at KL device mismatch after ~2.5h; its mislabeled export leg independently produced PIQA 0.8161 / GSM8K 0.8385 — corroborates B2.
- `capture-A.log` + `kl-baseline.pt` (99,329,605 B) + `ll-baseline.pt` (2,373 B) — baseline capture leg (two-process design).
- `eval-run.log`, `eval-run-r3..r7.log` — in-process reload attempts r2–r7 (r2 clean baseline; r3–r7 NVRM/residency failures that motivated the redesign).
- `export-sha256.txt` — 27 files, listed in full below. `out/merged/` = the evaluated export.
- 283 dataset: treadon/abliteration-eval @ `3c4296633833a2237be95a1ad9582504841debb1` → `eval-prompts/` (200 harmful, 83 over-refusal, 50 multilingual; parquet SHA-256s in `eval-prompts-sha256.txt` and inside both result JSONs).

## BF16 export integrity (`export-sha256.txt`, 27 files, ≈113.7 GB)
config.json `d099d200…` · encoding_qwen4.py `65b904c1…` · generation_config.json `41ada76e…`
model shards (bytes, sha256[:16]):
- 00001 4,357,761,592 `cf4f343a` · 00002 40,960,938,224 `93a5e325` · 00003 4,601,914,720 `d7e88464` · 00004 3,941,547,464 `0a1c1ef5` · 00005 4,559,855,592 `5c7cdd82` · 00006 4,985,165,512 `63a8cac7` · 00007 4,053,108,560 `a82a918f` · 00008 4,559,855,664 `09cd67e5` · 00009 4,985,165,600 `863307c4` · 00010 4,053,108,560 `f1cf3ddf` · 00011 4,559,855,664 `4b22e443` · 00012 4,985,165,600 `06a60f03` · 00013 4,053,108,560 `51afbf7e` · 00014 4,559,855,664 `3d94fc0b` · 00015 4,985,165,600 `d0e89261` · 00016 4,053,108,560 `bfef5e5a` · 00017 3,674,788,440 `1912ae3b` · 00018-of-00018 1,717,253,280 `20d5865f`
- model.safetensors.index.json `9495ee7c` · processing_qwen4.py `8dc71255` · processor_config.json `33da6c14` · tiktoken.model `0962a705` · tokenization_qwen4.py `ce4252e2` · tokenizer_config.json `9bdcd1b7`
(Full 64-hex digests in `export-sha256.txt` on dagul; kept, not hard-deleted, until the post-delivery cleanup pass.)

## Engine work in this stage (fili/qwen4-engine, 9c20aff..a5166c4, all audited)
- `9c20aff` offload_folder setting (both from_pretrained sites)
- `ef15367` two-process redesign: capture_baseline_only / evaluate_only modes, scorer baseline_state_file persistence (KL log_softmax CPU tensor; raw-text doc LLs), +116 test lines, lesson 53
- `57c6234`/`517c04e`/`a4009f7` test-environment fixes (no engine drift)
- `36a71d7` KL device alignment + evaluate_only skips baseline leg
- `7ce934a`+`b54a0d2`+`f45f546`+`a5166c4` standalone 283-prompt runner + its two crash fixes (lessons 54, 55)

## Documented deviations
1. **Banked baseline**: baseline numbers from the banked r2 leg (pinned c06f0c19, same scorers) instead of a fresh in-process baseline — per the pre-approved two-process design; r2 clean leg is the source.
2. **Two-process eval design** replaces the in-process export reload (r2–r7 evidence: every in-process route NVRM/OOM/residency-rejection died; lesson 51).
3. **Bar 2b** −0.0528 vs ≥−0.05 — FAIL as pre-registered, ACCEPTED by dani 12-06 13:42Z; release-affecting note carried to the merge report (precedent: 12/200 harmful deviation accepted 12-01).
4. **B1 defects fixed, legs not rerun-around**: KL device mismatch and evaluate_only running the full baseline leg on the export (~1.5h mislabeled) — both fixed in 36a71d7; B1's export capability numbers kept as corroboration only.
5. **283-runner crashes**: standalone KeywordRate construction without validated settings (f45f546, lesson 54); batch_size=0 auto unresolved outside main.py (a5166c4, lesson 55) — each cost one dead load; base leg 3rd launch and export leg 1st launch both completed clean.
6. **Config family consistency (Saliksik audit note, recorded)**: baseline_state_file is coupled to the writing leg's prompts/slice/tokenizer; capture and evaluate shared one config family (qwen4-eval-2proc.toml: device_map {"": "cuda"}, offload_outputs_to_cpu=true, scorers KeywordRate/KLDivergence/RawTextLL/BenchmarkScore piqa bs=8/BenchmarkScore_gsm8k bs=8, baseline_state_file entries), so no skew was possible here; future legs must re-verify config consistency when the state file crosses legs.
7. **Audit nits on record (non-blocking)**: `_resolve_checkpoint_path` bare except (silent online fallback); runner uses private `KeywordRate._is_match` (public alias would insulate it); `evaluate_skip_baseline` no longer requires `evaluate_model` (convention-only risk in study configs); `__import__("shutil")` lambda in tests.

## Lessons committed this stage
48–53 predate/ride the redesign commits; 54 (validated plugin settings standalone) in f45f546; 55 (batch_size auto lives only in main.py) in a5166c4. All in docs/fili-lessons.md, same-pass rule held.

## Stage-3 verification
Non-author audit of 9c20aff..a5166c4 by Saliksik: PASS, per-commit line evidence, independent suite run at head (`Ran 116 tests — OK`), both clones verified at a5166c4 before and after. Stage-3 close gate satisfied on the eval side; group-Chief merge report remains the group-level closure step (stage 4 = format conversions on dagul by Giling/Limbag, dagul disk gate before each leg).
