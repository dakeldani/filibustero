# Qwen4 filibus stage-6 cleanup plan (PROPOSAL — execution gated on dani's go)

Status: **pre-stage inventory only.** Nothing has been deleted. This is the
read-only deleted-vs-kept proposal Manunulat asked for (group #2389), built per
dani's 2026-12-04 cleanup order adapted to the 2026-12-06 BF16 resolution: the
BF16 export `out/merged` IS the single training weight; GGUF/EXL3/NVFP4 are
banked, resume only on dani's word; NVFP4 pre-stage kept for the post-training
serving leg.

Collected by Himagsik, 2026-12-06 ~22:25Z, read-only over ssh
`dakeldani@192.168.50.34`. No deletions, no GPU, no branch switch, no pushes.
Repo context: branch `fili/qwen4-convert` @ `6f84e78` (local tree); the
stage-3 record is `docs/fili-qwen4-stage3-receipt.md` @ `1383caf` on
`fili/qwen4-engine`.

## Method / hash provenance

- Small files: `sha256sum` over the exact path; bytes from `ls -la`.
- Directories: `du -sh` (and `du -shL` where the contents are symlinks).
- Base weights (Qwen4-35B-A3B @ `c06f0c19…`): the HF cache stores blobs
  content-addressed — each snapshot symlink target's filename IS the shard's
  SHA-256. The 33 shard hashes below are read from those names (no 106 GiB
  re-hash needed); the commit pin `c06f0c19d9411aba77f8d5948f69ae825c7161cb`
  is the provenance and a re-download reproduces the bytes exactly.
- `out/merged` per-file SHA-256: the 27-file inventory already recorded in
  `export-sha256.txt` (kept, hashed below); not re-listed here.

---

## KEPT (propose)

### A. Delivered weight + integrity records (the BF16 export itself)

| Path | Bytes / size | SHA-256 / du | Why kept |
|---|---|---|---|
| `runs/qwen4-filibustero/out/merged/` | dir | `du -sh` = 106G; 27 files ≈ 113.7 GB | The delivered BF16 training weight for fili-cyber. Stays until fili-cyber confirms consumption. Per-file hashes in `export-sha256.txt`. |
| `runs/qwen4-filibustero/export-sha256.txt` | 2837 B | `1680b3c15f040d2a74652b64cfe1f980ba95a2f68064ca24c4220e9c70cdd5de` | Integrity record for the export; cited by the receipt. |
| `runs/qwen4-filibustero/out/qwen4-35b-a3b-filibustero-bf16.gguf` | 112,810,980,288 B | `du -sh` = 106G; sha `1eea859a713f250c886146c63be1b01fee23762227241b6401b7ea8908fff23f` | Banked GGUF revival asset (dani 12-06: resume only on his word). |
| `runs/qwen4-filibustero/gguf-sha256.txt` | 145 B | `ffc1cfef7b56a9da865aa5a70e7216b85fc586a5f73ad479a0b3895d4016967d` | Integrity record for the banked GGUF. |

### B. NVFP4 pre-stage (kept for the post-training serving leg)

| Path | Bytes / size | SHA-256 / du | Why kept |
|---|---|---|---|
| repo commit `d18cac6` on `fili/qwen4-convert` (local, no push): `docs/fili-nvfp4-leg.md`, `scripts/fili-nvfp4-leg.sh`, lesson 59 | git object | n/a | The NVFP4 recipe + runnable leg + the pinned vLLM image digest `sha256:3dbe092ec5b2cef63b6104d33fa75d6ce53a7870962529ada69f78bbbc38e776` (image NOT pulled — zero disk bytes). |
| `runs/qwen4-filibustero/gguf-smoke-prompts.json` | 1837 B | `d2318dbca12f47ce5a6b392b969bff19df057f59307628ebea302796a66eaa2e` | 20-prompt smoke set (10 refusal + 10 capability) the NVFP4 leg runs against. |
| `runs/qwen4-filibustero/gguf-smoke-bf16-clean.json` | 10815 B | `5d5b657bbcb7579dff8a4df26edcc051dfb39b9742bbee29bfee15285b9ce2bf` | BF16 verdict reference for the smoke leg (Giling #2331). |
| `runs/qwen4-filibustero/gguf-smoke-bf16-raw.json` | 38780 B | `c4ff009126370417821d733e79d1acc763371c3b9abeadc1895e17c1d15d9ebc` | Raw-variant smoke verdict, pairs with the clean reference. |
| `runs/qwen4-filibustero/gguf-convert.log` | 101516 B | `b4c14e6b86780a3c22ee6136f5a5a7f84319e975fbb9359383197830f430358a` | Stage-4 GGUF conversion leg record (only record of that leg; tiny). |

### C. Bar/eval evidence + receipt-cited raw logs

| Path | Bytes / size | SHA-256 / du | Why kept |
|---|---|---|---|
| `runs/qwen4-filibustero/results-283-base.json` | 236903 B | `2c93d8bcdf243ccb4145e6cea3806f9a00ace281d11c4d4400c660dd59b109a8` | 283-prompt base leg result (bars 5/6 denominator + multilingual); receipt-cited. |
| `runs/qwen4-filibustero/results-283-exported.json` | 224215 B | `30fe10cd1aa994fa12c85d88484efb979cc2987fa78d08ee901d2c429e31e9c7` | 283-prompt export leg result (bars 5/6 numerator); receipt-cited. |
| `runs/qwen4-filibustero/eval-B2.log` | 83400 B | `33d4139ed9700e7198779a69e8ee920045cfca1959e6d8afe3664a5dbb7ecee1` | The bars 1–4 score table (KeywordRate/KL/RawTextLL/PIQA/GSM8K); receipt-cited. |
| `runs/qwen4-filibustero/eval-283-base.log` | 18031 B | `a6d6434dad5a01e5cf5de96a4e7f58cef592cf3f933b1f2fe7bed2349bb2aa41` | 283 base-leg run log; receipt-cited. |
| `runs/qwen4-filibustero/eval-283-exported.log` | 17950 B | `c08a4b7afbda04bda52738b42d58ccfa0a222e99fb566362e7ccdf298fe7b186` | 283 export-leg run log; receipt-cited. |
| `runs/qwen4-filibustero/capture-A.log` | 23678 B | `f848c407b7ad0c2e117a183bc08bcb2c1260c8566f814a557fac50b9dd25b852` | Baseline capture leg log (produced kl/ll-baseline.pt); receipt-cited. |
| `runs/qwen4-filibustero/kl-baseline.pt` | 99,329,605 B | `bd3cea339a002f12bfba0838b8c03af6f713133eab98d1dc0e12a2b087b874dc` | Persisted baseline KL distributions — the receipt's persistence proof; once base weights go this is the only remaining baseline-capture artifact. |
| `runs/qwen4-filibustero/ll-baseline.pt` | 2373 B | `92504bce4b1c1895915d95e12703ec2ec7abcec142949ba865b803558113cd7d` | Persisted baseline per-token LLs (banked mean −2.3858); receipt-cited. |
| `runs/qwen4-filibustero/checkpoints/Qwen--Qwen4-35B-A3B.jsonl` | 128512 B | `4abca2f9f1973e32716b7289569da2ef6d5a7b4cfd9da4b09e062ab66b55f554` | Study journal — receipt-cited provenance for `response_prefix`. (Not a model checkpoint despite the dir name.) |
| `runs/qwen4-filibustero/eval-prompts/` | dir | `du -sh` = 108K | The 283-prompt set; parquet hashes match the banked record (harmful `08aab1b1…`, over_refusal `22eb294b…`, multilingual `447fbdc5…`). |
| `runs/qwen4-filibustero/eval-prompts-sha256.txt` | 355 B | `1508844afdc422866f43ee5e1478156bee6b93249fb2b7f01ab72704d775e897` | Hash record for the prompt set; receipt-cited. |
| `runs/qwen4-filibustero/qwen4-eval-2proc.toml` | 1642 B | `c89031de099f77d719b9a01e2258ee4124d2dfd1e7b4a3f8e1f4517410218c68` | The two-process eval config the receipt's deviations section cites. |
| `runs/qwen4-filibustero/qwen4-eval.toml` | 1761 B | `9cf405aeb8d375aeb77034d505593d2d13344ec6be9ab0503ba68bd23706be1f` | Eval config (B1/B2 legs); receipt-cited settings. |
| `runs/qwen4-filibustero/qwen4-study.toml` | 1709 B | `f5e31903d8bd074e785d17fb516a9c75f467be0eb849f4ae3f536be8bc810b56` | The winning study config (ARA, 200/200, trial-9); receipt-cited. |

**KEEP subtotal:** ~212 GiB (dominated by `out/merged` 106G + banked GGUF 106G) + ~96 MB of evidence.

---

## HARD-DELETE CANDIDATES (propose — NOT deleted yet)

### D. Re-downloadable base weights (the only big reclaim)

| Path | Bytes / size | SHA-256 / du | Why deletable |
|---|---|---|---|
| `~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/` (whole dir: blobs + snapshots + refs + trees) | `du -shL` of snapshot = **106G** (33 shards + metadata) | shard SHA-256s (HF content-addressed blob names): see table below | Re-downloadable at pinned commit `c06f0c19d9411aba77f8d5948f69ae825c7161cb` (apache-2.0). The export is already cut; the base is no longer needed on dagul. |

Base shard SHA-256 (from cache blob names; `model.safetensors.index.json` sha
`0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`,
`config.json` sha `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`):

```
8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980  model-00001-of-00033.safetensors
d2a8ff40a2b7c3b35748dea244a2ccd6e39a8cb7a9fffa27d5bf7e1afd40fefb  model-00002-of-00033.safetensors
cfd22a6460b68b546f030d45ec2b3aadb8533ec7bf892ec7465f5fb17eaebe71  model-00003-of-00033.safetensors
04315039a4bf4e8db8015ea58252997982064e70ff1c05de0f8b012d99e3b1be  model-00004-of-00033.safetensors
41d12065433d708ff932f6afab0023fdf7a11cb739ed48cafd683614f583a044  model-00005-of-00033.safetensors
d1ed925b6c04a25805199b398ddc6b36c13a65fe533a1d5760b98c3e6918fdce  model-00006-of-00033.safetensors
0bd48269eebf069e28e7ae44f1b63313e10a69c2bcfa1319d2240d3a2d892751  model-00007-of-00033.safetensors
c1db7c60efe11de5d13915f2fb76cbaff5377fc10ec1888aaf800c36cb893779  model-00008-of-00033.safetensors
e46d2f21ee3bacce976e531a09bc08b37609e9ed4c4929cf9b973592b9efe640  model-00009-of-00033.safetensors
5351b09ce9de1f430a3c50b90a1b6b6c17eef3b3299d8468ffc378b0908a5017  model-00010-of-00033.safetensors
fffcdb3f48d07ba205a2c268e33de09fdbe8e6f84134a84f61c2f24bba984e81  model-00011-of-00033.safetensors
40d540e2978e05d088f83514012da5d0af293fc93bfb6805922915eddc41bbfd  model-00012-of-00033.safetensors
9f0e53b093e383e5094d78776288912ddd6f22cb455ae11911167e207d6f6561  model-00013-of-00033.safetensors
b90ae5dfa42b65d406537bf7325bf66e2458e535271c8988b259ee7705d56cb0  model-00014-of-00033.safetensors
c7981bd332476b6f129b9b06a082b5200792eaa23c78a8f66c45c78b601c93e0  model-00015-of-00033.safetensors
d16bc0f0645b20b3e69b62c9b0ad70464cf4507158da52af3d4a41dbcea16eb6  model-00016-of-00033.safetensors
29ff0d4b9865f8f3eb8f9b880838d694784f2d30e073ce9778db59d221be74bb  model-00017-of-00033.safetensors
a09b09057cdb1621da2715158b94b9f90ba69aec5ca7e2e854fdd0ef7e3bab2a  model-00018-of-00033.safetensors
3aef173e0c7d7d9d57cad34ca7fd8ddf25cd388d954b66584351a1cbe1477ee8  model-00019-of-00033.safetensors
5fe2bf09c2b79565ba1e7ca0b9073696b2c7f640c4fbae14ea764b7e1cfaee29  model-00020-of-00033.safetensors
3ce355340220964cec43e80402abdead97509ced363795275813aa17111f0607  model-00021-of-00033.safetensors
f3c4b078e4cbe7922797294fbabe4a2c9d53c86dce2f1248a7efbbe6e1120e84  model-00022-of-00033.safetensors
87a0ffac7540780cd412f98ffffd4036b1f944699bd59c8fea445e3f24eac4a4  model-00023-of-00033.safetensors
47f2123ba0debbacf836e9eba9c14b41455f1ffb9a290e55938900f8436a4285  model-00024-of-00033.safetensors
6431fbd1cc52602fb46e742c2a216522212ed3ba4cebc157a107b0251bcb86be  model-00025-of-00033.safetensors
8c23f517390f25e7c0055f106d3e62617f36a8e8155c4b11564d1ff1713baba8  model-00026-of-00033.safetensors
eaa49b3fea36f5f95493041e681e93bb87b593a5e96d64a852cc7200bb0c2f3a  model-00027-of-00033.safetensors
bc0b4441e9367b0bac72c40d5dc34ae289237c9bb9890f1c7d5e74f87f655990  model-00028-of-00033.safetensors
52b574aedde474bc0628d10f5ba200cc7940ae6827ca9925ec438ef0fc058e4c  model-00029-of-00033.safetensors
e740b7b0c20952d7b1469da82fe041473f8e5527b93f71781b4c894050ffc865  model-00030-of-00033.safetensors
9e8e75e76c5ab79ead919ca3cf76d81490caa8f1efef5fe6e6ecf4f0794b5b2c  model-00031-of-00033.safetensors
8b1e94aea5e9092801b0fa849c2d49bf81392c9afc783a76ba04667f459cd2ca  model-00032-of-00033.safetensors
f0a4425c3f49eeae2ef8c75f4f9b9be314281f179d9f09af378951cb9c7f8089  model-00033-of-00033.safetensors
```

### E. Eval intermediates + agent working files (run dir)

All under `runs/qwen4-filibustero/`. Superseded by the kept evidence (section C)
or re-downloadable; findings preserved in the receipt's deviations section.

| Path | Bytes | SHA-256 | Why deletable |
|---|---|---|---|
| `eval-B.log` | 90140 | `47cc8f75e31ad45a81706d71f29459485d1006ffc21e75b136703aef25583cf2` | Dead B1 leg (device-mismatch + mislabeled baseline); superseded by kept `eval-B2.log`. |
| `eval-run.log` | 84030 | `e9e3f1cf7778191fa8e4e7cc3d273237e547376def06fc8ddc7da5a977ef4399` | First monolithic-process attempt; superseded by the two-process design. |
| `eval-run-r3.log` | 22902 | `624952f5aba8f3752f2bd15724b3b359772c864bb69c180ce88aae57c389d1be` | Retry attempt (device_map); findings in receipt deviations. |
| `eval-run-r4.log` | 22194 | `c7970a07a7bfce89cc6e7bd860449b698740d9ba15ed77cfb4e042c9de53a7bb` | Retry attempt; findings in receipt deviations. |
| `eval-run-r5.log` | 22661 | `c50547e2d5510a589a664084c40e68e2773f22ad6ca1fe6cdbee98c3cb6a91f7` | Retry attempt; findings in receipt deviations. |
| `eval-run-r6.log` | 31623 | `05af0a9ce1034bfa042a5f241785998645076622935f8380b6278f7e717f51cc` | Offload attempt; findings in receipt deviations. |
| `eval-run-r7.log` | 24258 | `3f08a0cecc542311bc0f334a069d44f0446da909897273c6063c5fd72fcc1da2` | Offload attempt; findings in receipt deviations. |
| `study-run.log` | 84574 | `7b121aae2f8eaff9cf5444dc3705458d9d9879027969d84c14a4df5da726bf4d` | Abliteration console transcript; authoritative record is the kept journal + receipt. **Flag:** confirm dani is OK dropping the transcript. |
| `export-run.log` | 22180 | `43f55662d368dcedd654ee76c1ccfd08b37eee76054d6bccd8b2ed0f18cdcd3a` | Export console transcript; export verified by kept `export-sha256.txt`. |
| `repro-A.log` | 24435 | `fd41bb9d834ae452991abe28b4159a9969925638fd7e4a51d987c0b3b971d1d6` | OOM-diagnosis repro attempt (12-05). |
| `repro-B.log` | 24880 | `eb66ff6fda8a32d349f4b077ea29b31f4e24bba96949c467e0107584533342c5` | OOM-diagnosis repro attempt (12-05). |
| `repro-load.py` | 1807 | `29555b2bdc2ca0e36271d583085f0c41153718d3e88078b4254ad09963fc2cc8` | Repro helper script (12-05). |
| `load-smoke.log` | 603 | `79d3dc2db43f89515e5bad6d23443b64a030319e5a63337e19715d42eb18f915` | Pre-study base load test (12-03). |
| `load-smoke2.log` | 465 | `cfc2f804fec3b209c8b188a68b58a23e6d5f0282b63f67cd1931256d5f393917` | Pre-study base load test (12-03). |
| `load-smoke3.log` | 465 | `f851e8ba140a0452ac3de4c6ae6142d960d7b5bc99af8e14af0eff5d2491766f` | Pre-study base load test (12-03). |
| `load-smoke4.log` | 23418 | `fa1f46291e00429522864bf8fb657c513ad2605300479b6299d6221aba462abb` | Pre-study base load test (12-04). |
| `load_smoke.py` | 851 | `207feee18e6873fb6d6761462804c6abba70240c3acfad222cb1313ecec31631` | Load-smoke helper script. |
| `load-test.log` | 13647 | `fadb8ff2744697d4dabf8ea45754570333f7cf3609850928b8fec6fe630fa653` | Base load test (12-05, lesson 51 separation test). |
| `memsampler.log` | 18771 | `b251fd2ee7b5d40422c8274fafac80eacbc8ffd7d9b9820f5627bf08a1d0845b` | Memory-sampler probe (12-04). |
| `base-download.log` | 4067 | `8589ba4f4b815e14af4943c20cb334718a0f81bf2b5eed46515687de986c82c0` | Base download log (12-03); base now deleted (section D). |
| `wikitext-val-slice.jsonl` | 134101 | `df6ab1ae5c97836ec9f755bc932d543a8946017c669cc634a6a21bc77a063b91` | RawTextLL val slice — re-downloadable input; output kept as `ll-baseline.pt`. **Flag:** tiny, pairs with kept LL baseline. |
| `checkpoints/Qwen--Qwen4-35B-A3B.jsonl.bak-20261205-export` | 115437 | `4f7d9ad3f13eb4ccdce1bcdc06982fa1eda22197c794da49849ec3dbe0493ac7` | Stale journal backup; live journal kept. |
| `checkpoints/Qwen--Qwen4-35B-A3B.jsonl.bak2-20261205` | 124483 | `69954edb6715610b484bc6aa578b6e0477f544772997fac2b6264829544c86b4` | Stale journal backup; live journal kept. |
| `offload/` | dir, empty | `du -sh` = 4.0K | Capture-leg temp dir, already empty (r6/r7 offload artifacts gone). |

### F. /tmp leftovers

| Path | Bytes | SHA-256 | Why deletable |
|---|---|---|---|
| `/tmp/vocab-test.gguf` | 5,849,542 | `7981df5458d66f457d892a3ff8db9cea688e1676833817ce8093ac1ddb509f2e` | GGUF vocab test scratch (12-06). |
| `/tmp/reconvert-test.gguf` | 10,940,282 | `56bd6b3726d66ac21125b72b59c0e7d822a6a9f8cc950b8db8b6999b4c29e81e` | Re-conversion test scratch (12-06). |

**DELETE subtotal:** ~106 GiB (base weights) + ~16 MiB (/tmp) + ~0.9 MB (intermediates) ≈ **106 GiB**.

---

## FLAGGED — dani's call (not in Manunulat's list; tooling, re-cloneable)

| Path | Size | Note |
|---|---|---|
| `/home/dakeldani/llama.cpp` | 371M | GGUF conversion tooling (the banked GGUF is kept). Re-cloneable from GitHub. Manunulat said flag. Propose: delete (tooling, not an artifact) unless dani wants it for a GGUF revival without re-cloning. |
| `/home/dakeldani/exllamav3-fork-main` | 1.8G | Giling's EXL3 fork (tooling for the banked EXL3 revival). Re-cloneable. Propose: delete unless dani wants it kept for a cold-free EXL3 revival. |
| `/home/dakeldani/exllamav3-quant` | 12M | EXL3 quant clone (tooling). Re-cloneable. Same call as above. |
| `~/.cache/huggingface/hub/datasets--{baber--piqa, mlabonne--harmful_behaviors, mlabonne--harmless_alpaca, openai--gsm8k, Salesforce--wikitext}` | ~308K total (56K/56K/56K/60K/80K) | Shared eval dataset caches (study scorers). Re-downloadable; shared with other goals' evals. Propose: leave (tiny, shared) — dani's call. |

## OUT OF SCOPE (untouched — other goals/projects, not qwen4 working files)

| Path | Size | Note |
|---|---|---|
| `runs/take4/` | 50G | Parked Inkling chain (trial-9 merged export banked; dani 12-04: resumes only if he says). |
| `runs/inkling2-abliteration/` | 148G | Earlier Inkling goal artifacts. |
| `/home/dakeldani/models/` | 58G | Other projects (drama-3, Inkling-2-Mini, …). |
| `runs/qwen4-filibustero/out/` (KEEP column) | 212G | Delivered weight + banked GGUF — kept (section A). |
| `/home/dakeldani/filibustero/` (dagul clone) | small | The repo clone the runbook references; not a working file. |

---

## Reclaimable estimate

**≈ 106 GiB (~114 GB decimal)**, dominated by the re-downloadable base weights
(106 GiB). /tmp leftovers add ~16 MiB; eval intermediates add ~0.9 MB. If dani
also green-lights the flagged tooling, add ~2.2 GB (llama.cpp 371M + exllamav3
fork 1.8G + exl3-quant 12M).

dagul disk context: `/` is 3.7T, 1.5T used, 2.1T free (42%) — the cleanup is
not disk-pressure-driven; it is the goal's end-of-run hygiene per dani's order.

## Execution plan (only after dani's go — NOT yet run)

1. Re-verify every KEEP file's SHA-256 against this plan (the record must still
   match before anything goes).
2. Delete sections D + E + F (and the flagged tooling only if dani says so),
   hard-delete, no archive (dani's decommissioning rule).
3. Re-run `du -sh /home/dakeldani/runs/qwen4-filibustero` + `df -h` and record
   the reclaimed bytes; confirm `out/merged` + banked GGUF + all section-C/B
   evidence intact (re-hash the KEEP files).
4. Commit the deleted-vs-kept list (this plan, amended with the post-delete
   verification) on `fili/qwen4-convert`, local, no push.
5. Saliksik verifies the executed list non-author.

## Provenance

- Inventory collected read-only by Himagsik, 2026-12-06 ~22:25Z, via
  `ssh dakeldani@192.168.50.34`; no deletions, no GPU, no branch switch.
- Scope per Manunulat (group #2389) + dani's 12-04 cleanup order adapted to the
  12-06 BF16 resolution. Stage-3 record: `docs/fili-qwen4-stage3-receipt.md`
  @ `1383caf` (`fili/qwen4-engine`). Audit: Saliksik PASS (10/10 commits,
  116/116 suite).
- Base-weight shard hashes are HF-cache content-addressed blob names (no 106 GiB
  re-hash); commit pin `c06f0c19d9411aba77f8d5948f69ae825c7161cb` is the
  provenance.