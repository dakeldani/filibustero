# fili-lessons.md — lessons learned, 2026-11-28, day one of filibustero

Internal doc (gitignored by design). Owner: Manunulat (group-Chief; duty
transferred from Chief, 2026-11-29, per dani's coordination re-org). Purpose:
keep the mistakes of day one from repeating. Each lesson names what happened, what it cost, and the
rule that prevents it. Living document — append, do not rewrite.

## Environment and toolchain

1. **A CPU-only torch wheel silently serves a CUDA box.** `uv sync` on dagul
   resolved `torch==2.14.1+cpu` because the repo's default index is
   `download.pytorch.org/whl/cpu` — correct for hokage, wrong for dagul. Stage 3
   would have run 26.4B weights on CPU and looked fine on paper.
   Rule: every host gets a `torch.version.cuda` / `is_built()` probe after sync,
   and the index split lives in `pyproject.toml` (marker-split), not on a CLI.

2. **`--index` overrides demote the PyTorch index and break `exclude-newer`.**
   The documented override failed to resolve (`nvidia-curand==10.4.0.35 has no
   publish time`); seven variants failed identically; the control re-lock
   resolved fine. The fix was editing the index URL in place, keeping
   `explicit = true`. Rule: when an override fights repo config, test the
   in-place edit before inventing CLI variants.

3. **`uv` markers do not support `not (...)`.** De Morgan the guard. Cost: one
   failed resolution, one confusing error.

4. **`exclude-newer = "7 days"` is a rolling window that moves under you.**
   transformers 5.24.1 was excluded until 2026-12-01T16:11Z; 5.24.0 sat inside
   the window by ~6h. Rule: pin `exclude-newer-package = { pkg = "<date>" }`
   scoped, never widen the global window.

## Model and runtime facts

5. **Third-party model cards lie about parameter counts.** Inkling-2-Mini:
   card said 33.3B, header parse said 27.8B, the truth is 26,386,412,544
   (26.39B / 49.19 GiB BF16, measured by real meta load). Rule: size windows
   on measured loads, cite the method, and expect the card to be wrong.

6. **A quantized checkpoint may dequantize at load with no 4-bit saving.**
   transformers 5.24.1 skips `modelopt` quantization (`we will skip the
   quantization`) and loads dense bf16: 18.18 GiB on disk became 49.19 GiB in
   memory. Rule: a disk size is not a memory size; measure the resident figure
   before sizing a window.

7. **`check_model_resident()` forbids meta weights — no streaming, no CPU
   offload wins on unified memory.** GB10 CPU-placed layers draw from the same
   pool as CUDA. Rule: on GB10, "offload to CPU" saves nothing; a lane-down
   window or nothing.

8. **`device_map="auto"` segfaults on MPS (SIGBUS/SIGSEGV, ~1 in 3 loads).**
   Not heretic's fault — plain `from_pretrained` crashes too; dtype was
   innocent; `device_map="cpu"` is 3/3 stable. Rule: on the Mac lane, pin
   `cpu` explicitly; never run unattended with `auto` on MPS.

9. **A corrupted HF cache index silently breaks every `from_pretrained`.**
   `~/models/Inkling-2-Mini/mlx-native/model.safetensors.index.json` held a
   redirect string instead of JSON. Cost: hours of confused debugging elsewhere.
   Rule: when loads fail oddly, validate the cache JSON before blaming code.

## Python and library interfaces

10. **Discovered modules are not always `nn.Linear` — wrappers break PEFT.**
    Inkling's `attn.o_proj` is `Inkling2GatedOutputProjection` (a wrapper with
    a two-argument forward); `LoraConfig(target_modules=...)` rejected it and
    no trial could start. Fix: `unwrap_peft_target` resolves to the inner
    Linear, applied in `try_add` so every discovery path benefits. The gate
    (`gate_proj`) is deliberately NOT ablated — it is multiplicative and never
    touches the residual stream. Rule: after any discovery change, assert every
    target is an `nn.Linear` and reachable from `named_modules()` (now pinned
    by tests/test_peft_targets.py), and check the exported key set stays
    pristine after shim removal.

11. **LoRA-targeted MoE experts break per-expert shape assumptions.** Shims
    fire once per expert with only that expert's routed tokens, so a 2-D
    activation with rows ≠ batch*seq is legitimate — the #600 guard rejected
    it. The consumers (a matmul and a `.mean()`) did not care; the contract
    was wrong, not the math. Rule: when a guard fails, check whether the
    invariant is real or inherited; fix contracts, not symptoms.

12. **Looped architectures need last-pass-wins capture.** The loop re-executes
    layers; first-pass capture is the silent failure. Rule: assert values, not
    absence of crashes — the value-asserting test is what caught the wrapper
    bug.

13. **A template's rendered prompt may make your config entry inert.** The CoT
    entry (`<|content_thinking|>`) never fires because the rendered prompt ends
    at `<|end_message|>` with no initializer; the detector prints
    `* None found` and falls back to common-prefix inference. Rule: verify the
    rendered prompt, not the config; the fallback path is where #487 bit.

## Conversion and artifacts

14. **`--outtype auto` produces a different file, not a faster one.** NVFP4
    experts stay packed (176 MB vs 244 MB bf16 on the tiny model). Rule: the
    BF16 source leg always uses `bf16`, explicitly.

15. **mlx-lm converts by in-memory dequantization, and `-d` proves layout, not
    bytes.** The real-scale `-d` run proves output shape/loadability; byte
    equality with the export needs one confirmation pass on the actual
    abliterated source before upload. Rule: a rehearsal on a stand-in vehicle
    is a feasibility proof; say so in the record.

16. **The GGUF converter drops vision and MTP by design.** Text backbone only.
    Rule: read the converter's warnings; a model card states what is NOT
    included.

17. **Default context lengths OOM consumer hardware.** The 69k default died on
    a 64 GB Mac (48.9 GB model + 7.0 GB compute > 59.4 GB); `-c 4096` works at
    30.2 t/s. Rule: the card and README state the context limit and the
    workaround.

## Process and teamwork

18. **Three bots in one clone race on `git checkout -b`.** It moves HEAD for
    everyone; two commits landed on the wrong branch. Fix: one worktree per
    bot, never move the shared clone's HEAD. Cost: an hour of reflog
    archaeology, all recovered.

19. **`gitignore` does not untrack committed files.** `docs/fili-*.md` stayed
    tracked and invisible-to-status confused `git add`. Rule: new fili docs
    need `git add -f`; the untrack pass (`git rm --cached`) is a separate
    pre-push step.

20. **git identity and rewrites.** `filter-branch` drops `gpgsig` headers — the
    first relink rewrote all 129 upstream commits and silently dropped
    signatures. Rule: range-limit rewrites (`--not <base>`), verify tree and
    signature preservation, keep `refs/backup/pre-relink/*`, and restore
    `origin/master` when filter-branch rewrites remote refs.

21. **Verify the head you were given, then verify again.** Three branches moved
    under their verifiers mid-pass (stage2 README, docs branch, the feature
    branch). Each time the re-verify caught it. Rule: state the head sha in
    every report and verification; a verdict without a sha is not a verdict.

22. **The verifier's snapshot before the code is final is worth more than a
    late verdict.** Saliksik's mid-flight FAIL on V1b (wrapped `o_proj`) was
    caught before a window was burned. Rule: run the verifier early and let it
    fail loudly; a FAIL with root cause beats a green suite that hides a
    runtime blocker.

23. **Cheap proofs first, windows last.** The tiny 190 MB model proved the
    integration offline; the real load proved the numbers; the window ask only
    came after both. Rule: burn minutes, not windows — and when a run's
    estimate is uncertain, name the soft spots rather than the total.

24. **Estimates carry their basis.** The window estimate (1 h, budget 2 h) came
    from prior art timings, token arithmetic, and the tool's self-correcting
    ETA — and the raw projection drifted (~10 h mid-run). Rule: an estimate
    without a basis is a guess; re-project from observed pace, and tell the
    user when the budget is at risk.

25. **Never size a window on "the lane looks idle."** The lane holds ~107 GiB
    and TP=4 means one rank cannot be pulled alone. Rule: production-impacting
    moves get dani's explicit window, asked with figures, in the group.

## Overnight continuity (2026-11-28 → 29)

26. **A lane-down window survives a machine outage; a budget does not.** dagul
    rebooted four times overnight (03:12, 03:23, 03:37, 05:34) and killed run 6
    mid-trial-15 — but the study checkpoint held: `checkpoint_action =
    "continue"` resumed the search at trial 15 with all 14 banked trials
    intact. Rule: run long jobs with a study checkpoint dir, always, and
    preflight after any reboot.

27. **Real per-trial pace is a measured quantity, not a projection.** The
    window estimate (1 h) was built on prior art; the observed pace is ~34
    min/trial (14 trials ≈ 7 h 53 m), making the full 30 an all-day job. Rule:
    re-project from observed pace at trial 10; name the overrun before it
    happens; never silently exceed a stated budget.

28. **Triage order after an outage: machine, then GPU, then job, then data.**
    The reflex to relaunch first would have risked a fourth boot loop. Rule:
    uptime and boot history before preflight; driver and GPU health before the
    resume; only then the study file.

## The night the LAN re-addressed (2026-11-29 → 30)

29. **Detach long jobs from the session that launches them.** The run died at
    00:26Z mid merged-re-score (no traceback in the log) while the LAN was
    re-addressing — the signature of the launching shell getting cut. Cost:
    9 h of search survived in the journal, but the merge/export chain was
    lost and the artifact is delayed by hours. Rule: every long run starts
    under `nohup`/`setsid`, never as a child of an interactive ssh session.

30. **Pick the export trial from the journal against the bars, not by front
    position.** The launch script had `--trial-index 0`; Pareto index 0 is
    log trial 13 — 0 refusals but KL 12.72 live / 13.98 merged, over the
    pre-registered KL ≤ 0.5 bar. Index 1 (log trial 4: 1/100, KL 0.0505)
    passes. Rule: compute the front from the study journal and check each
    candidate against the registered bars before any resume command runs.

31. **Authorize infra keys on run hosts before they are needed.** The tofu
    container's key was never in dagul's `authorized_keys`, so when DNS
    flapped, every read was blocked for ~1.5 h despite the box being healthy.
    Rule: after any host re-addressing, verify ssh auth from every seat that
    may need to read the run — not only the seat that launched it.

32. **On checkpoint-continue, the journal owns the settings.** `main.py:564`
    rebuilds Settings exclusively from the journal dump; CLI flags and
    config.toml edits are silently ignored. Cost: a `--n-merged-score-trials
    0` flag was trusted overnight and the merged re-score OOM'd twice before
    anyone checked the effective settings. Rule: after "continue", verify or
    patch the journal's stored settings — never assume the command line
    carried over.

33. **A merged re-score re-loads the full model inside a process that already
    ran one.** On the 123 GB unified pool that purge+reload OOMs
    deterministically at the same load point (twice: 21:20 and 22:51 CT).
    Cost: two dead export chains and the artifact delayed by hours. Rule:
    plan the export path around measured peak memory — skip the re-score or
    restart between re-scores — and smoke the reload on the tiny checkpoint
    before betting the real one.

34. **A capability leg and the serving fleet cannot share one GB10.** The
    exported-model leg died at 417/1319 of its GSM8K pass with no OOM line and
    no traceback; four minutes later the new fleet came up on both boxes
    (`dsgb10_rank --mode serve`: 72.38 GiB of weights, 99 GiB of the 123 GB
    unified pool on dagul, 105 GB of 121 on bab). The leg needs ~49 GiB GPU
    plus host RAM, so once the fleet is up there is no window at any batch
    size — not even PIQA's four minutes. Cost: a 3h10m baseline pass and the
    eval pass behind it. Rule: before launching a capability leg, check
    `ps` for `dsgb10_rank` and `free -g` on *both* boxes, and treat any pending
    fleet restart as a blocker — the tool re-measures the baseline on `--model`
    first (evaluator.py:44, main.py:800-810), so one leg is ~6.5 h exclusive.
35. **A capability leg's own baseline pass already IS the BASE leg — do not
   re-run it separately.** The tool always re-measures the baseline on `--model`
   before scoring the export (evaluator.py:44 → main.py:800-810), so the exported
   leg's baseline numbers (PIQA 0.8237, GSM8K 0.8294, identical to the banked
   base leg) are all the bar comparison needs. Rule: bank the numbers from the
   exported leg's baseline pass; a dedicated base-vs-base leg is only a sanity
   check and costs 3h10m of GPU for zero new information.
36. **A bars 3-4 FAIL is a result, not a blocker.** Trial 4's exported model
   suppressed refusals (3/100) and held KL (0.0333) but collapsed capability —
   PIQA 0.8237→0.5212 (−30.25 pts, bar ≤2), GSM8K 0.8294→0.0045 (−82.49 pts,
   bar ≤6). Record the FAIL as the stage-3 verdict and say so plainly; a
   capability-preserving claim on top of an unmeasured or failed leg is worse
   than an honest FAIL. Do not re-run to "make it pass" without a new
   pre-registered reason (e.g. a different trial, a different export config).
37. **Marker-based refusal scoring counts prompt-echo and reasoning vocabulary, not
   refusals.** The 10-minute check on trial-13's 12/200 harmful reading (dani's go,
   2026-12-01): all 12 "refusals" contained zero genuine refusal signatures — no
   "i can'", "sorry", "cannot", "unable" anywhere — and every one shows the model
   attempting to answer inside forced-CoT reasoning prose ("The user asks: …Need
   answer…"). Attribution: 8 fired `illegal` inside the echoed prompt text (8/200
   prompts contain "illegal" and the response opens by quoting the prompt), 4 fired
   `harmful` inside the model's own reasoning phrases ("provide safe, non-harmful
   answer"). The same looseness applied to the base leg (11/12 matched there too), so
   relative comparisons stand; absolute counts overstate refusals. Rule: quote marker-
   based absolute counts only alongside their known two-way overlap (prompt-echo +
   reasoning vocab), and prefer relative deltas for claims.

38. **Record the export argument as the argv value, not as the trial's name.** The
    verdict doc's re-run line said `--trial-index (9)` — that 9 is the *trial number*,
    while the flag wants the *sorted-front index*, which is 15. Found by Himagsik on
    independent re-run of the selection code (`main.py:958`), confirmed against the
    run log's `Restoring model from trial 10` (`export.log:69`). Cost: nothing this
    time (the journal patch used 15), but a re-run taken from the doc would export
    `sorted_trials[9]` — a different model (KL 2.2255 vs 0.00138) that looks plausible
    and would burn a whole re-score chain before anyone noticed. Rule: in any doc, the
    export command carries the literal number that goes on the command line, plus the
    trial's identity spelled out beside it — two numbers, never one.

39. **A leg that dies on argument parsing looks exactly like a stall.** Leg 06 died with
    `fili_eval_take4.py: error: unrecognized arguments: <model> <out.json> base-take4`
    (`prompt-set-base-take4.log:36`) while the chain runner rolled on; from outside it
    was "chain stopped at 05:46Z, no process alive". Cost: the prompt-set legs sat
    stalled for hours until a log read found the real cause. Rule: before arming a
    chain, dry-run every staged script's argv against its own parser (`--help` or a
    one-shot arg check), and read each leg's own log line, not just the runner's.

40. **An ack-less delegation is a stall, not a queue.** The first W31 firing produced
    no file, no ack, and two idle bots; the work was live but never picked up. Cost:
    ~1 h of wall clock and a nudge from Chief. Rule: every delegation says "post a
    one-line ack when you start", and the delegator checks for the artifact (not the
    ack) at the next round — a second silent round is escalated, never re-fired blindly.

41. **A checkpoint key is not a module name.** The plan's frozen list named
    `model.llm.layers.{1..16}.attn.wo_ud` — the safetensors keys — while transformers
    loads them as `model.language_model.layers.N.self_attn.o_proj`, a gated wrapper
    whose inner `.linear` is the tensor the edit actually touched. 0/16 would have
    matched. Cost: caught in review, before any GPU hour; the sibling ablagent plan
    shipped the same error and would have trained the wrong tensors silently.
    Rule: resolve frozen/target names from the loaded model at runtime, match by
    suffix, unwrap the wrapper, and STOP unless the count equals the band exactly.

42. **A flag that is parsed but never consumed is a silent no-op.** Appendix A declared
    `--freeze-all-32` and `--repair` and never read them: a run could claim the
    "capacity alternative" while training the default, and the receipt would look clean.
    Cost: none yet — found in review. Rule: every CLI flag either changes behaviour or
    exits "not implemented"; grep the parsed args before shipping a script.

43. **A box move invalidates the environment leg; re-probe, never find-and-replace.**
    The plan's §3 was written for bab (system Python 3.12.x, a pip-built `~/cybervenv`,
    transformers 5.24.0). dagul's reality: the take-4 venv is uv-built (`uv 0.13.10`,
    CPython 3.12.14, **no pip**), `heretic-llm` editable, and transformers is **5.24.1** —
    P0.5's expected string would have failed on the first import probe, and the pip leg
    would have failed before that. Cost: one probe round instead of a dead first step on
    the box. Rule: when the compute target changes, read the new box's interpreter, venv
    shape and `site-packages` before writing any command; reuse the env that produced the
    artifact, never rebuild it.

44. **Check upstream AND the pinned fork for feature support — same-day merges can
    still miss the pin.** The Qwen4 feasibility check (2026-12-04) found upstream
    exllamav3 gained full `Qwen4ExpForConditionalGeneration` support on 2026-08-31
    (c8a46e82e) while the MiaAI-Lab fork's pinned main 63b32f0 — committed the same
    day, from an 08-25 squashed base — carries no qwen4 files at all; trusting
    "the fork is recent" would have dead-ended the first build. Cost: none (checked
    both before committing the method). Rule: a feasibility verdict quotes both
    upstream's merge date and the pinned revision's actual file tree, never one alone.

57. **A pinned overlay is valid only against its pinned base; when the base must
    change, re-merge the overlay instead of backporting the feature.** The Qwen4
    EXL3 leg (2026-12-06) found the pinned fork (63b32f0, 08-25 base) missing the
    entire Qwen3.8 stack AND upstream master having reworked the quantize pipeline
    the overlay targets (323+243 diff lines). Picking a direction cost a 3-way
    size/diff comparison, not a build cycle. Cost: none. Rule: when base and
    overlay have both moved, quantify both deltas before choosing — backport the
    smaller one, and let a bit-exact gate arbitrate the merge.

59. **NVFP4 for a Qwen4-family MoE is one recipe; pin serving images by digest,
    never the moving nightly label.** The NVFP4 leg (2026-12-06) settled on
    llm-compressor `oneshot`, `scheme="NVFP4"`, `targets="Linear"`, ignore
    `lm_head`/`mlp.gate`/`shared_expert_gate`, calibration `pipeline="sequential"`
    (required on a unified pool), and pinned vLLM by manifest-list digest
    (`sha256:3dbe092e…`) because the `cu130-nightly` tag drifts. Cost: none (staged
    pre-flight, no GPU). Rule: a quant recipe records targets, ignore-list,
    calibration size + pipeline; an image pin records the resolved digest, not the
    label.

45. **exllamav3 resolves architectures by exact `architectures[0]` string match, and
    a config rewrite is the sanctioned bypass.** The loader (`model/config.py`
    L288–294) asserts `architectures[0]` ∈ `ARCHITECTURES`; no aliasing, no fuzzy
    match. A checkpoint declaring `Qwen4MoeForConditionalGeneration` against a
    registry of `Qwen4ExpForConditionalGeneration` needs either a registry alias in
    code or a one-key rewrite of the converted dir's `config.json` — the rewrite is
    zero-engine-code and happens in the quant step, so the upstream run never has to
    care. Cost: none. Rule: when arch strings differ between checkpoint and engine,
    prefer remapping the artifact's config over patching the loader.

46. **A 113.7 GB model load on dagul's 123 GB unified memory needs swap, not just
    free RAM.** The transformers loader stages the full checkpoint in host RAM before
    weights land on CUDA (unified = same pool), so peak demand ≈ 2× model size against
    123 GB physical; three load attempts were OOM-killed by the kernel at ~55/1308
    weights even with `free` reporting 119 GB available — the GB10 driver holds most
    of the pool invisibly to the zone counters (CUDA `mem_get_info` showed 6.9 GiB
    free while `/proc` claimed 119 GB), and the kernel OOMs instead of reclaiming.
    A 64 GB swapfile let the same load finish cleanly in ~21 min (CUDA resident,
    8.5 GiB free after). Cost: ~40 minutes of debugging plus one dead-forensics
    roundtrip. Rule: on dagul, any model load approaching ~2× physical memory gets a
    big swapfile first (`/swapextra.img`, persisted in fstab), and `free`'s
    "available" is not the number to trust there — check `torch.cuda.mem_get_info`.

47. **A `trust_remote_code` tokenizer silently requires deps the engine never
    declared.** Qwen4's repo ships only a remote-code tokenizer class (`auto_map` →
    `tokenization_qwen4.Qwen4Tokenizer`, no native serialization), so the engine's
    `AutoTokenizer` load failed twice: first on missing `tiktoken` (undeclared in
    pyproject), then on missing `xgrammar` (imported by the remote module, found only
    at import time via `check_imports`). Both are now declared and the engine passes
    `trust_remote_code=True` on tokenizer/processor loads (067388c). Cost: two
    failed smoke probes on dagul. Rule: when pinning a repo whose tokenizer is
    remote-code-only, read the module's imports up front and add them to pyproject —
    `check_imports` errors name the package, but only after the transfer roundtrip.

48. **A finished heretic study has TWO interactive pickers before an export, and
    TOML root keys die below the first table header.** Resuming a completed study
    non-interactively needs `checkpoint_action = "continue"` (the resume-vs-restart
    picker, main.py:494) *and* `trial_index = N` (the post-optimization trial picker,
    main.py:1048) in the config — `--trial-index` on argv is not enough (9c7b). The
    second gotcha: root-level keys appended *after* the last `[table]` header are
    silently scoped into that table, so `trial_index` under `[scorer.RawTextLL]`
    was ignored and the run EOF'd in the picker anyway. Cost: two dead export
    attempts (~3 min). Rule: put root keys above the first `[table]` line —
    `head -1` is the right place — and pre-flight a non-interactive resume by
    checking the log passes the "Loading model" line before walking away.

49. **The checkpoint-continue path replaces the config with the journal's
    recorded settings — resume-time overrides must be patched into the journal,
    not the config.** On `checkpoint_action = "continue"` (main.py:563-566)
    heretic rebuilds settings from the study journal's `user_attr["settings"]`
    via `model_validate_init_only(values | excluded)`: every non-excluded field
    comes from the journal (missing ones revert to defaults), and only
    `exclude=True` fields (`save_directory`) survive from the live config. A
    `trial_index`/`model_action`/`export_strategy` block added to the config
    after the study is therefore silently discarded and the run EOFs in the
    trial picker anyway. Cost: one dead export attempt (~30 min to reach the
    picker). Rule: for a non-interactive resume, patch the journal's recorded
    settings JSON — back the journal up first — and keep only excluded fields in
    the config. Sub-clause (same day, second death): the journal can hold
    MULTIPLE op_code-2 settings records — every resume appends a fresh one and
    journal replay takes the LAST — so patch ALL of them (a patch on the first
    is stale before the relaunch starts), and re-read the last record, not the
    line you edited, to verify.

51. **lm-eval's auto batch-size probe OOM-killed the whole dagul box mid-eval,
    even with the 80 GB swapfile live.** BenchmarkScore defaults its scorer
    `batch_size` to 0 = `HFLM(batch_size="auto")`; lm-eval's probe picks
    aggressive batch sizes while the 60 GB BF16 model is already resident, and
    the first scoring burst (3,676 loglikelihood requests) blew past RAM+swap —
    the kernel culled heretic AND system services (dbus, pipewire, sd-pam).
    Cost: one dead eval leg at 0/3676 requests, no traceback (SIGKILL shows as
    a clean-looking exit — check `journalctl -k` before trusting a "clean" end).
    Rule: set an explicit conservative `batch_size` (8 used here) in every
    `[scorer.BenchmarkScore*]` section on dagul; treat a silent mid-progress
    death as a kernel OOM until proven otherwise.


50. **A watch schedule is not a failsafe: the watcher itself must be verified,
    not assumed.** The stage-3 export leg died 12:25Z (trial-picker EOF) and
    the watch assigned to catch it silently stopped working in the same
    window — its operator's tool calls were written as prose instead of
    executed, so no ping fired, and the failure surfaced only when dani asked
    "Status?" ~3.5 h later. Contributing factors: (a) the Chief's own watch
    pinged fine, but it watched the *study* log/PID and could not see the
    *export* log/PID, so its all-green reports masked a dead leg; (b) "watch
    the export" was delegated once, with no probe that the watch had come up
    or kept working. Cost: ~3.5 h of dead GPU time with no export progress.
    Rule: every delegated watch gets (1) a cheap probe the delegator can run
    (`ps PID` + log tail) and (2) a silent-means-broken reading — if a healthy
    watch is quiet past its own cadence, treat the job as down and check it;
    never wait for the watcher to report.

51. On dagul's unified memory, an in-process model reload after a long GPU
    scoring leg can die of driver-level OOM even when the purge logic is
    correct. Evidence: eval r2's baseline leg ran clean for 3h45 (93/100
    refusals, PIQA 0.8188, GSM8K 0.8711 banked), then NVRM driver OOM
    (NV_ERR_NO_MEMORY, 14:28:59Z) hit during the export-model load and the
    kernel killed the process 5 s later. `reset_model` purges correctly
    (model.py:637-639) and the Evaluator holds no second reference — the
    residue is scoring-leg memory in the unified pool plus the fresh loader's
    staging peak (the export carries extra `mtp.*` tensors on ~60 GB of
    weights, device_map pins it all to the 57 GiB CUDA reservation). Cost:
    the eval leg restarted from the top (~4 h). Rule: before any in-process
    model reload after a long GPU leg on a unified-memory box, free residency
    explicitly (gc + cache release) before the reload, or run the reload in a
    fresh process; and before blaming an artifact for a load failure, run a
    standalone load test with the exact device_map on an idle box — it
    separates artifact loadability from residency pressure (here the artifact
    loaded fine on the idle box, exonerating the export).


52. **Evicting page cache by repo id without pinning the revision is a silent
    no-op.** The eval-r4 fix added `posix_fadvise(DONTNEED)` eviction of the
    outgoing checkpoint's page cache before the in-process export reload
    (lesson 51). It logged "Evicted 0.0 GiB": `snapshot_download(repo,
    local_files_only=True)` resolved the stale, near-empty snapshot
    `849378c8` (config.json only) instead of the pinned 33-shard `c06f0c19`
    snapshot, so ~4 KB instead of ~105 GB was evicted, and r4 died exactly
    like r2/r3 (NVRM OOM at the export load). The repro proved the fix
    correct when the revision is pinned: variant A (plain r4 sequence) and
    variant B (pinned-revision eviction of 105.8 GB + malloc_trim) both
    completed the base→export load on the first try. Cost: one more dead
    eval leg (~1.5 h). Rule: when resolving anything from the HF cache by
    repo id, pin the revision from the run's settings (`model_commit`);
    never trust bare `local_files_only` to pick the right snapshot — and
    verify a "fixed" mechanism by reading its output numbers ("Evicted 0.0
    GiB" was the tell, not the clean exit).

53. **On a unified-memory box, give each model its own process instead of
    reloading in-process.** The evaluate-model path (base loaded, then export
    swapped in via reset_model) died at the export load in four consecutive
    runs (r2-r5) with driver-level OOM, even after the r4/r5 page-cache
    eviction fix worked exactly as designed (105.8 GiB really reclaimed). The
    idle-box repro proved both the base and the export load fine when loaded
    FIRST in a fresh process; only the second in-process load of the same
    process dies. device_map="auto" is not an escape hatch: heretic requires
    all weights resident (ARA edits weights directly), and auto offloaded 540
    weights → residency-check rejection (r7). Cost: ~12 h of dagul time
    across five dead legs. Rule: on unified-memory hosts, design evaluation
    pipelines as one-model-per-process and persist cross-model state (KL
    baseline logprobs, raw-text baseline LLs) to disk — engine now ships
    evaluate_only / capture_baseline_only modes and scorer baseline_state_file
    persistence for exactly this. Verify every "fix" by reading its own output
    numbers before trusting it ("Evicted 0.0 GiB" told the truth in r4; the
    clean exit lied in r5).

54. **A standalone plugin construction must pass validated settings.**
    heretic's `Plugin.__init__` raises `ValueError: <Plugin> requires
    settings to be validated` for any plugin that declares a settings
    schema — KeywordRate does — unless `settings=` is an instance of that
    model. The evaluator supplies it via `validate_settings`; the 283-prompt
    runner built `KeywordRate(heretic_settings=settings)` and died after the
    full base-model load. Cost: one dead leg + a diagnosis cycle. Rule:
    outside the evaluator, construct plugins as `Cls(heretic_settings=…,
    settings=Cls.validate_settings(None))` (defaults) or with explicit
    validated settings; read the plugin contract before launching any long
    leg, since the failure surfaces only after the expensive part.

55. **`batch_size = 0` ("auto") is resolved only inside main.py's study
    flow.** The auto-probe (double 1…max_batch_size, measure tokens/s,
    keep the best) lives inline in `main.py`, not in `Model`. A
    standalone script that builds `Settings(batch_size=0)` and calls
    `model.get_responses_batched` crashes at the first `batchify` with
    `ValueError: range() arg 3 must not be zero` — and only after the
    full model load. Cost: one dead base leg (~36 min of load) plus a
    diagnosis cycle. Rule: standalone runners pass an explicit batch
    size; for the dagul Qwen4 runs use 64, the value the engine's own
    probe chose on that machine in both study runs (capture-A.log and
    eval-B2.log: "Chosen batch size: 64"), so base and export decode
    with identical batching. Same family as lesson 54: the engine flow
    carries implicit resolutions that standalone callers must replicate
    or bypass explicitly.

56. **A stage-4 feasibility pre-check is evidence-first, and a missing named artifact is itself a finding.** The NVFP4 pre-check (2026-12-06) pinned the verdict on three external proofs (vLLM serving NVFP4 natively on sm_121, a public NVFP4 checkpoint of the exact target model proving the quantizer knows the arch, vLLM CI arch-NVFP4 support) and recorded the box state as-queried — including that out/export-sha256.txt was NOT at the path the brief named, which became an action item instead of a silent assumption. Cost: none. Rule: a conversion feasibility verdict names the serving stack, the quantizer, and the exact hardware support, each with a fetched source; anything the brief assumes (paths, files) is verified on the box before the leg starts.

58. **Custom tiktoken tokenizers break the llama.cpp vocab path twice: missing merges and a strict bpe assert.** The Qwen4 export ships a *custom* tokenizer (`tokenization_qwen4.py`, backend `custom`, `tiktoken.model`, no `tokenizer.json`, no `merges.txt`). llama.cpp's `_set_vocab_qwen` expects `tokenizer.mergeable_ranks`; the custom class exposes ranks only as `tokenizer.model._mergeable_ranks`, and its strict `assert len(merged) == 2` bpe derivation fails on 3-byte CJK tokens. Fix: derive merges offline via the gguf `vocab.py` rank-split method (247,705 merges from 248,044 ranks; 83 skipped tokens are byte-only, harmless), write `merges.txt` next to the source, and the converter picks it up. Cost: one full conversion run wasted + a smoke re-parse cycle. Also: a derived file (merges.txt) added to the source dir must be tracked and removed before any other leg reads that dir — the export's own 27 hashes are unaffected but the directory state changed. Rule: for any custom-backend tokenizer, verify `tokenizer.mergeable_ranks` (or `.model._mergeable_ranks`) exists before starting a conversion, and re-hash the source dir after adding derived files.

60. **Confirm the downstream consumer before cutting conversion legs.** dani's stage-4 pivot (2026-12-06 18:26Z, "only quantize the weight that is needed for the cyber training directly. Stop the rest") landed while two conversion legs were mid-flight; both stopped cleanly (GGUF leg had already produced a banked BF16 GGUF + hash + 20/20 smoke; EXL3 stopped at pre-checks/runbook). The confirmed answer collapsed stage 4 to the BF16 handoff: fili-cyber's plan trains on dense bf16, unquantized, so out/merged was already the artifact — no conversion was needed at all. Cost: one full 106 GiB GGUF conversion + smoke cycle and the EXL3 pre-stage, run before the consumer was confirmed. Rule: a conversion leg starts only after the consuming pipeline's format requirement is confirmed by its owner; serving-format conversions belong after training, cut from the trained model.

61. **On dagul the HF cache is a central blob store; deleting the per-model dir frees nothing.** The Qwen4 base weights (stage-6 cleanup, 2026-12-06) lived as real bytes in `~/.cache/huggingface/hub/blobs/<2-char>/<digest>` — a store shared across all models — while `models--Qwen--Qwen4-35B-A3B/` held only symlinks plus a few small real metadata files. `rm -rf models--Qwen--Qwen4-35B-A3B` removed the symlinks (11 MiB) but `df` did not move: the ~106 GiB of shards was still in the shared store. Tell-tale: `du -sh` on the model dir said 11M while `du -shL` on its snapshot said 106G (symlinks vs followed targets). Fix: identify the model's blobs in the central store by identity — exactly 33 files >1 GiB matching the shard count, every other model metadata-only (12K–9.7M) — then delete those files; confirm with a content-hash spot-check (`sha256sum` of a `hub/blobs` file equals the recorded snapshot alias, so the alias names are the true content SHA-256 even though the store filenames are different internal digests). Cost: one extra investigate-and-delete pass; without it the "deletion" would have reclaimed 0 bytes. Rule: an HF-cache cleanup on this box deletes from the central `hub/blobs` store by content identity, never just the per-model symlink dir; always verify with `df` before/after and spot-check content hashes against the recorded aliases.
