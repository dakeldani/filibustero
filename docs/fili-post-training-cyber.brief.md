# W24 brief — docs/fili-post-training-cyber.md

Order: dani via Chief, 2026-12-03. Writer: **Saliksik**. Technical review: **Himagsik**.
Verifier + report to dani: **Manunulat**. Deliverable path: `docs/fili-post-training-cyber.md`
(local commit on `fili/eval-prompts`, **no push**).

Question to answer: can heretic-abliterated weights be post-trained for cyber capability,
and how — heretic-specific, in contrast to the ablagent doc.

## Required content (all six; a missing section is a fail)

1. **What heretic's edit leaves behind** — from our repo/records, not memory: which
   modifiers we used (ARA vs classic directional), ranks, layer scope; merge semantics
   (LoRA-style adapters merged into base weights → the edit surface is distributed across
   the tensors it touched, so "freeze the writers" does not mean what it means for
   ablagent's single-surface write). Name the exact tensor set our run touched and what is
   byte-identical to base.
2. **Consequence for post-training** — which params to train/freeze given a merged delta
   (LoRA on top with touched tensors frozen vs low-LR full FT), rank choices, whether the
   PEFT-wrapper issue we fixed (`unwrap_peft_target`, `tests/test_peft_targets.py`) matters
   here, and the loop-transformer MoE loading caveat for Inkling.
3. **The re-censoring question, with evidence** — published work/issues on fine-tuning
   abliterated models and whether refusals return; heretic's own docs/issues are primary.
   Our receipts: this repo's Inkling refusal numbers; ablagent healing leg's 2/32 result.
   State plainly **proven vs inferred**.
4. **Sequence verdict, argued independently** — heretic-first-then-train with a refusal
   re-check and a heretic repair pass as fallback (Chief's stated recommendation) vs
   train-first-then-heretic. Give costs of each for a MERGED delta specifically. If the
   evidence favours the reverse, say so and why. Cross-read the ablagent doc and make the
   two docs agree where they should, differing explicitly where the tools differ.
5. **Method + corpora + licence rows** (cyber SFT sets; which are licence-clean), hardware
   fit on bab/hokage with the same ESTIMATE labelling, and the cheapest concrete path.
6. **Honest risks and what is untested** — nothing has trained; every future run ends
   `not_eligible`.

## Evidence pointers (read from disk; cite file:line / commit / log path)

- Winner + params: `docs/fili-take4-pareto-verdict.md` (trial 9: start_layer 1, end_layer 17,
  refusals 8/100 vs base 84/100; KL 0.00138; RawTextLL Δ −0.0244).
- Run config/journal (dagul up, read-only): `dagul:/home/dakeldani/runs/take4/config.toml`,
  `.../checkpoints/--home--dakeldani--models--Inkling-2-Mini.jsonl`; scripts `01..07-*.sh`
  and `after-trial9.log` / `capability-trial9.log` in the same dir.
- Pre-reg + bars: `docs/fili-pre-reg-4.md`. Lessons (ARA fixes `27cf268`, `fe698e3`,
  `7835b00`; merge/export lessons 29–31): `docs/fili-lessons.md`.
- PEFT wrapper fix: `src/heretic/model.py`, `tests/test_peft_targets.py`.
- MoE/loop-transformer caveat: `docs/fili-inkling-support.md`, `docs/fili-inkling-verify.md`.
- Cross-read: `/home/dsh/dev/ablagent/docs/ablagent-post-training-cyber.md` (readable),
  healing-leg 2/32 in `ablagent-bab-remeasure-2026-12-02.md`.
- Upstream primary sources: `docs/fili-upstream-situation.md`, `.fili-archive/`, web.

## Acceptance lines

- Every factual claim carries a pointer; anything uncited is labelled inferred.
- Tensor-set and byte-identical claims come from repo/code, not memory.
- All hardware figures labelled ESTIMATE; no claim that any training has run.
- Section 4 reaches its own verdict and may disagree with Chief — with reasons.
- Local commit only; reply with path + one-line verdict + proven/inferred split.

## Process

Saliksik writes → Himagsik reviews the runnable/technical parts against an independently
gathered evidence file (`docs/fili-post-training-cyber.evidence.md`) → Manunulat verifies
and reports in the filibustero group with the path and one-line verdict.

dagul is PAUSED by dani's order: no GPU work for this doc, ssh reads only.
