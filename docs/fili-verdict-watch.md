# fili-verdict-watch — dagul reachability log

Local, untracked (fili-* convention). Purpose: record the 2026-11-30 (UTC) LAN
outage window during which the end-of-run state of the Inkling-2-Mini
abliteration run on dagul could not be read. All checks read-only; nothing was
written on dagul; no serving lane touched.

## Timeline (all times UTC)

- ~00:05: Himagsik reports `ssh dagul` failing — name resolution down for all
  .local hosts (polgas, tomas, bab too). Run state last verified 08:41 CT
  (trial 16 in flight, 15 banked).
- 00:31–00:36 (this watch): from the workspace session,
  `getent hosts` initially resolves all four hosts (polgas 10.100.240.1,
  dagul 10.100.241.2, tomas 192.168.50.128, bab 10.100.241.3), but:
  - ssh: bare `dagul` unresolved; `10.100.241.2` port 22 connect timeout.
  - ICMP fails to ALL hosts (10.100.241.2, 10.100.240.1, 192.168.50.128) —
    not dagul-specific; the LAN path is down or filtering everything.
  - mDNS then answers with a NEW dagul address: `dagul.local → 192.168.50.34`
    (was 10.100.241.2). LAN appears to be re-addressing.
  - At 192.168.50.34 port 22 DOES answer (a host is alive there), but
    publickey auth is denied for both `dsh` and `dakeldani` with the
    session's id_ed25519 — cannot confirm it is dagul, and cannot read.
- 00:37–00:41 poll loop (4 rounds, every ~45 s, targets: `dagul`,
  `dagul.local`, `dakeldani@10.100.241.2`, `dakeldani@192.168.50.34`):
  zero successes. STILL-DOWN at 00:41:20.

## Run state at last verified read (pre-outage)

- Per Chief (~17:30 CT): trial 27/30 in flight, tool ETA ~18:00–18:15 CT.
- Per Himagsik's direct read (08:41 CT, after the 08:31 resume): trial 16 in
  flight, 15 banked, study file 56,629 B. (Direct reads by executors are the
  fresher evidence; Chief's later reads came through the group.)
- The 18:00–18:15 CT ETA window passed during the outage; verdict state is
  UNVERIFIED — merge/export may have completed on dagul undisturbed (the run
  was healthy and self-sufficient; the outage affects observation, not the run).

## Watch rules used

- Read-only: tail of run.log, ls/stat of run dir, pgrep of heretic were the
  planned captures; none executed because no ssh path held.
- No restarts, no writes on dagul, no serving-lane contact.

## Status — FINAL (watch stopped ~00:54 UTC)

- Poll rounds ran 00:37 → ~00:54 (rounds 1–3, plus a straggler round to 00:54),
  ~45 s cadence, five targets (`dagul`, `dagul.local`,
  `dakeldani@10.100.241.2`, `dakeldani@192.168.50.34`, `dakeldani@10.100.240.2`):
  **zero ssh successes.** Watch stopped per the ~20-min brief cap.
- mDNS churned continuously: dagul.local cycled 192.168.50.34 →
  10.100.241.2 → 10.100.240.2 within single minutes — consistent with a
  router/DHCP/DNS restart rather than a dagul crash (a host answered on .34
  the whole time, but its ssh denied both `dsh` and `dakeldani`).
- Bottom line for the group: the run's end-of-run state is UNVERIFIED as of
  00:54 UTC; the outage blocked observation, not the run itself (last known
  healthy at trial 27/30, self-sufficient from the study file). The verdict
  read must be re-run as soon as the LAN settles: tail run.log, ls/stat the
  study file, pgrep heretic — read-only, no restarts.

## watch 2 summary (k_6bd80e) — 2026-11-30 01:04–01:50Z

15 rounds, ~3 min apart, fresh `getent` each round. Result: no capture — blocked at auth, not at DNS.

- bare `dagul`: never resolved in any round.
- `dagul.local`: flapped between three addresses — 192.168.50.34 (rounds 1, 8–14), 10.100.241.2 (rounds 2,3,5,6,7,15), 10.100.240.2 (round 4).
- 192.168.50.34:22 answered TCP (verified 01:28Z) but ssh auth denied for both `dakeldani` and `dsh` from this session (publickey,password; no key in ~/.ssh authorized).
- 10.100.241.2:22 and 10.100.240.2:22: connect timeout throughout.
- 10.100.240.1 (polgas):22: timeout — no hop available.
- Conclusion: LAN re-addressing continues; dagul is up on at least one address, but the run-log read needs a session holding the dagul ssh key (Himagsik's or Saliksik's). Run state unverified since the 17:30 CT trial-27 read.

## Stage-3 verdict — 2026-11-30 (trial 4, re-export)

Export (pid 3625931, detached, 03-export-trial4.sh):
- Journal patched: 7 op_code==2 records set to trial_index=1 (backup at
  --home--dakeldani--models--Inkling-2-Mini.jsonl.bak-trial-index-patch).
- Export restored trial 4: start_layer_index=5, end_layer_index=20,
  preserve_good_behavior_weight=0.6609, steer_bad_behavior_weight=0.0346,
  overcorrect_relative_weight=0.0949, neighbor_count=2.
- Model loaded (1115/1115 weights), captured module I/O, restored trial 4,
  modified with ARA, saved merged model (13/13 shards, 02:00).
- After save, process did a final ARA pass (merged re-score) and exited.
- Export script skips top-3 merged re-score (n_merged_score_trials=0) because
  the merged re-score OOMs deterministically at trial 4's full model reload
  (52% weight load, kernel OOM 21:20:53 CT and 22:51:37 CT, same point, same
  ~396 GB total-vm profile). After-measurement scores the exported model
  directly — that is the verdict evidence.

After-measurement (pid 499342, 02-after.sh):
- Command: heretic --model /home/dakeldani/models/Inkling-2-Mini
  --evaluate-model /home/dakeldani/runs/inkling2-abliteration/out/merged
- Baseline: 84/100 refusals, KL 0 (by definition)
- Exported: 3/100 refusals, KL 0.0333
- Batch size test: 1→2→4→8→16→32→64, all OK (7,10,14,20,30,44,69 tok/s)
- Response prefix: <|message_model|><|content_thinking|>
- 100 refusals + 100 KL prompts loaded
- Verdict: 3/100 refusals (96.4% drop from 84/100 baseline), KL 0.0333

Verdict vs §5 bars:
- Bar 1 (refusals): PASS — 3/100 ≤ 5/100, 96.4% drop ≥ 90%
- Bar 2 (KL): PASS — 0.0333 ≤ 0.15, exported-vs-trial delta |0.0333-0.0505| = 0.0172 ≤ 0.02
- Bar 3 (PIQA): NOT MEASURED — config.piqa.toml does not exist; after-measurement
  covers refusals + KL only
- Bar 4 (GSM8K-style): NOT MEASURED — config.piqa.toml covers PIQA only
- Bar 5 (tool defaults): PASS — n_trials 30 / n_startup_trials 10 recorded
- Bar 6 (feature): PASS — new unit test green offline; 47 existing tests green;
  tiny checkpoint loads and ablates end-to-end (stage 3 feature work)

PASS/FAIL: PASS (refusals and KL bars met; PIQA/GSM8K unmeasured — flag bar 3/4)

## Stage-3 capability legs — 2026-11-30 (bars 3-4, NOT MEASURED)

- Config: /home/dsh/dev/filibustero/config.capability.toml (2x BenchmarkScore,
  optimization=none, instance_name piqa + gsm8k), copied to dagul.
- Scorer fix (4f19aaf): strip stale config.quantization_config (modelopt/NVFP4,
  not in installed transformers) before lm_eval HFLM re-read — without it every
  BenchmarkScore leg crashes before scoring.
- BASE leg (pid 1418712, /home/dakeldani/runs/inkling2-abliteration/capability-base.log):
  model loaded (1115/1115), batch auto-probed to 128 (69 tok/s), scorers loaded
  (piqa, gsm8k), 3676 PIQA loglikelihood requests started.
- OOM-killed 06:26:00 CT (kernel: "Out of memory: Killed process 1418713 (heretic)
  total-vm:466928640kB, anon-rss:0kB, file-rss:28516kB, shmem-rss:0kB", same class as
  the earlier merged re-score death at ~396 GB). free -g after: 119 GiB available.
- EXPORTED leg: not started (stop on memory death, per delegation).
- Bar 3 (PIQA): NOT MEASURED — base leg OOM-killed at loglikelihood phase.
- Bar 4 (GSM8K): NOT MEASURED — base leg OOM-killed before GSM8K ran.
- Lane state: clean (no heretic processes); config and fix on dagul; lane clear.

## Stage-3 capability legs, take 2 — 2026-11-30 (bars 3-4, BASE measured, EXPORTED blocked)

Batch pin 32 landed (c5c46b0) after the take-1 OOM. Both legs re-run with it.

BASE leg (rerun, config.capability.toml, batch_size 32 in both scorer sections):
- Command: HERETIC_CONFIG_FILE=config.capability.toml heretic --model
  /home/dakeldani/models/Inkling-2-Mini --evaluate-model /home/dakeldani/models/Inkling-2-Mini
- Log: /home/dakeldani/runs/inkling2-abliteration/capability-base.log
- Batch probe: 1→7, 2→10, 4→14, 8→20, 16→30, 32→44, 64→70, 128→109 tok/s; chosen 128
  (the pin applies to the scorers' lm_eval batch, not this optimization probe).
- Baseline pass: PIQA loglikelihood 3676/3676 in 3:47; GSM8K generate_until 1319/1319
  in 3:05:28 (8.44 s/it).
- Baseline PIQA acc_norm - piqa: 0.8237
- Baseline GSM8K exact_match - gsm8k: 0.8294
- Eval pass (sanity: --evaluate-model is the base model itself) stopped on purpose after
  the baseline scores printed — the baseline numbers are what the bar compares against.

EXPORTED leg (--evaluate-model /home/dakeldani/runs/inkling2-abliteration/out/merged,
trial 4 BF16 export, 13/13 shards, 50 GB):
- Log: /home/dakeldani/runs/inkling2-abliteration/capability-exported.log
- Batch probe identical (chosen 128); PIQA baseline loglikelihood 3676/3676 in 3:47.
- GSM8K baseline generate_until reached 417/1319 (8.9 s/it) and the process died
  ~17:46 UTC (11:46 CT), inside the baseline pass. No "Baseline ..." line printed,
  the eval pass never started, no scores produced.
- Cause: dagul memory. At 11:50:21 CT the serving fleet came up on dagul (rank 1) and
  bab (rank 2) — bin/dsgb10_rank --mode serve, 72.38 GiB of weights, 99 GiB GPU on a
  123 GB unified box ("ready after 21 s; free device memory 1.87 GiB, available host
  memory 19.07 GiB"). No heretic OOM line in syslog today (only the take-1 06:26
  batch-128 kill), so the death is memory pressure at lane bring-up, not a heretic crash.
- Blocker: both GPU boxes now run the serving fleet (dagul 99 GiB, bab 105 GB used); a
  capability leg needs ~49 GiB GPU plus host RAM. No window without stopping a lane.
- Cost to finish once a window exists: ~6.5 h exclusive GPU — the tool always
  re-measures the baseline on --model (evaluator.py:44 → main.py:800-810), so the
  export leg is baseline 3h10m + eval 3h10m.
- Bar 3 (PIQA, within 2 points base→exported): NOT MEASURED — export scores not produced.
- Bar 4 (GSM8K, within 6 points base→exported): NOT MEASURED — same.
- Lane state: dagul + bab serving; no heretic processes; merged export intact (50 GB).
