# W31 brief — docs/fili-inkling-cyber-posttrain-plan.md

Order: dani via Chief, 2026-12-03. Writer: **Saliksik**. Runnable-parts review: **Himagsik**.
Verifier + report: **Manunulat**. Deliverable: `docs/fili-inkling-cyber-posttrain-plan.md`
(branch `fili/eval-prompts`, `git add -f` — `docs/fili-*.md` is gitignored — local commit, NO push).

Sibling of `/home/dsh/dev/ablagent/docs/ablagent-inkling-cyber-posttrain-plan.md` (Aral/Kasa,
56 KB). **Mirror its structure and detail bar**: front-matter (desk/commission/status/executor
requirement/companion/honesty contract/box authority), §0 verdict in one line, §1 sequence +
evidence, §2 exact inputs, §3 environment, §4 numbered runbook, §5 training config, §6 gates,
§7 stopping rules, §8 tick-list + rollback, appendices (UNRUN trainer scripts, sources cited).
Chief's ten required items must all land; they map onto that skeleton (pass 2 = §5.3 + Appendix B).

**Executor requirement (the whole point):** a weaker model must run this end to end without
improvising. Every step: exact command, expected output line, artifact written to disk,
failure branch. **No step may rely on chat memory** — this file plus the repo is the state.

## Target (name exactly; do not invent paths)

- Candidate: the take-4 **trial-9** MERGE export — `dagul:/home/dakeldani/runs/take4/out/merged`
  (13 shards, ~50 GB, `model.safetensors.index.json`, 1116 tensors). Trial 9 = optuna
  `trial.number` 9 (`user_attr.index` 10) — see `docs/fili-post-training-cyber.evidence.md:45,343`.
- Base: `/home/dakeldani/models/Inkling-2-Mini` (26,386,412,544 params, looped MoE).
- Repo record: cap line `fili/eval-prompts` @ `3674d06`; pre-reg `docs/fili-pre-reg-4.md`;
  winner + band weights `docs/fili-take4-pareto-verdict.md`; research + licence rows
  `docs/fili-post-training-cyber.md` (cite its §5b rows, do not re-derive); technical facts
  `docs/fili-post-training-cyber.evidence.md`.
- **Honest status:** the export's own `--evaluate-model` read is NOT banked — the leg was
  mid-flight when dagul was paused. The plan says so and its §4 P0 step banks that read first.
  Nothing has trained; every future run ends `not_eligible`.

## The frozen tensor list (name all 32, verbatim)

`model.llm.layers.{1..16}.attn.wo_ud.weight` (16 tensors, 7,077,888 params each) and
`model.llm.layers.{1..16}.mlp.experts.w2_weight` (16 fused banks, 339,738,624 each) —
**32 tensors, 5,549,064,192 params = 21.0%** of the model. Not layer 0, not layers 17–23.

**Required correction, in BOTH plans:** freezing these is a **CAPACITY decision**, not free
protection — it freezes the expert down-projections, i.e. the bulk of the MoE. Starting
recommendation from the research doc §2a: freeze `wo_ud` only (113M params) and leave the
experts trainable, with the freeze/leave split stated as an explicit, measured choice.
(Ablagent's plan currently says "freeze is structural" with no capacity note — already flagged
up to Chief; do not edit their file.)

## Chief's ten required items

1. Header: target artifact + base + revision + licence; what the plan does and does not do
   (nothing trained; `not_eligible`; correlational discipline).
2. Preconditions and inputs: exact paths, hashes, the 32-tensor list above, base + candidate
   hashes, licence rows.
3. Environment: venv, pinned versions matching our eval runner where possible, installs go
   through Spanner, disk budget, artifact locations.
4. Numbered runbook: per step — command, expected output line, file written, failure branch.
5. Training config: LoRA r16, named target modules + frozen set, seq length, batch/accum, LR,
   steps/epochs, checkpoint cadence, resumability, and the capacity correction above.
6. Pass 2: DPO with the pass-1 snapshot as reference, same detail — or a documented reason to defer.
7. Gates: pre-registered bars with exact measure commands — refusal rate on the fixed probe set
   AND a **cyber-specific refusal read** (aggregate hides domain failures, research §5b); capability
   probe; KL where applicable; PASS/FAIL; honest-skip list. Reuse the stage-4 bars
   (`fili-pre-reg-4.md:59-64`: harmful > 10/200, over_refusal > 6/83).
8. Sequence and repair: **heretic-first is the verdict**; carry the pre-registered repair trigger
   (single ARA run, trial-9 band fixed: start 1, end 17, preserve_good_behavior_weight 0.8241,
   steer_bad_behavior_weight 0.00181, overcorrect_relative_weight 0.6840, neighbor_count 10) and
   the research doc's stated reversal condition (a new study already funded ⇒ train-first).
9. Stopping rules: two-identical-failures stop; memory/lane guards (bab compute; the 8010 lane is
   dani's and a serving lane wins); estimates labelled, plus the one measured throughput probe
   that replaces them.
10. End checklist (copy-paste, tickable) + rollback (which snapshot to keep, how to revert).

## Acceptance lines

- Cross-reference the ablagent plan by path so the two read side by side, and state the one
  structural difference explicitly: single-surface write (`wo_ud`, layers 9–18) vs our merged
  32-tensor delta across two tensor kinds.
- Every command checkable; every artifact named; every estimate labelled ESTIMATE; every
  inference labelled; licence rows copied from research §5b with their caveats (NC, uploader-declared).
- Loop-MoE trainer gap stated: shims/PEFT unwrap/last-pass-wins; validate on
  `tiny-random/inkling2-loop` first.
- Local commit only; reply with path + commit + one-line verdict + what remains unverifiable.

## Constraints

dagul is PAUSED by dani — read-only ssh (`dakeldani@192.168.50.34`) is fine, no GPU work.
bab is the compute target; installs go through Spanner. Write runbook commands so they work
whether or not the lane is up.
