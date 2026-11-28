# fili-formats.md — the artifact format chain (BF16 → GGUF + MLX)

Stage 1 deliverable. Owner: Limbag (pub). Check date for every Hub/runtime claim below: **2026-11-28**.
No uploads in stage 1 — this is the chain, the pins, and the licence verdict that must hold before any prep.

Standing rules this doc encodes:

- **One BF16 source, two legs.** Every artifact is converted from the same BF16 checkpoint. No leg is
  ever produced from the other leg's output.
- **Nobody publishes except dani.** Prep stops at the button; the upload legs are named, not run.
- **Licence gate first.** No prep for a family whose licence row is not green (section 1).
- **Report numbers.** Every throughput and every checksum is recorded with its check date.

---

## 1. Licence gate — Inkling-2-Mini: **GREEN (apache-2.0)** — verdict, do not re-derive

| field | value | evidence (checked 2026-11-28) |
|---|---|---|
| repo | `thinkingmachines/Inkling-2-Mini` | https://huggingface.co/thinkingmachines/Inkling-2-Mini |
| revision at check | `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` | Hub API `sha` |
| card licence | **`apache-2.0`** | card front-matter `license: apache-2.0`, `license_link: https://www.apache.org/licenses/LICENSE-2.0` |
| card prose | "**License:** Apache 2.0" (§1 General Information) | card README |
| gated | `false` — no click-through, no token needed to download | Hub API `gated` |
| separate LICENSE file | **none** — the licence lives in the card front-matter only | repo file list (15 files, no `LICENSE`) |
| extra terms | [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) linked from the card — a *policy*, not a licence restriction; Apache-2.0 rights are not conditioned on it | card §1 |

**Verdict: prep may start. Green.** Our abliterated derivative stays apache-2.0: the artifact repo must
carry (a) the full Apache-2.0 text, (b) attribution to Thinking Machines Lab as the base model with the
base repo id and revision, and (c) a statement of what we changed (abliteration) — see section 5.

The **tool** licence is separate and unchanged: the repo is AGPL-3.0-or-later and keeps p-e-w/heretic
attribution. AGPL on the code, apache-2.0 on the weights — no conflict, do not mix them in the card.

Other rows (only what is needed now; anything missing or unclear goes to Saliksik, never asserted from memory):

| family | row | status |
|---|---|---|
| Qwen | apache-2.0 | green |
| DeepSeek | **per-variant** — verify each repo, not the family | verify before prep |
| Thinking Machines Inkling-2-Mini | apache-2.0 | **green, this row** |

---

## 2. The source of truth — one BF16 checkpoint, produced on dagul

Producer: Himagsik (abliteration runs on dagul). The chain starts here; nothing below invents weights.

The released upstream checkpoint is **not** BF16 — it ships mixed-precision `NVFP4` (experts, layers 0–19)
and `MXFP8` (layers 20–23) under `quantization_config.quant_method = "modelopt"`, with a
`hf_quant_config.json` sidecar. `config.json` says `dtype: bfloat16` for the *non-expert* tensors only.
So the BF16 source is either the abliteration output (a plain BF16 HF tree — the real path) or, for a
rehearsal, the released checkpoint dequantized by the converter (section 3.3).

The source directory must contain, at minimum:

```
config.json                 architectures: ["Inkling2LoopForConditionalGeneration"], model_type inkling2_loop
                            text_config.loop_config {core_start 6, core_end 18, num_passes 3, gate_rank 64}
                            vision_config (23-layer tower), mtp_config, all the hybrid/sconv/softcap hparams
model*.safetensors (+ index)  BF16 text backbone, expert tensors now dense
mtp.safetensors             the MTP head (target_layer_ids [5,23,41,48])
tokenizer.json, tokenizer_config.json, special_tokens_map.json, tiktoken/tokenizer.model, chat_template.jinja
```

Facts that break conversions if dropped (all read from the upstream `config.json`, 2026-11-28):
26.4B total / 3.4B active, 24 layers with the **middle 12 run three times** (`num_passes: 3`),
128 routed experts with 8 per token, `vocab_size` 201024 (`unpadded_vocab_size` 200058, tiktoken BPE),
sliding window 1024 on 20 of 24 layers, `final_logit_softcapping` 30.0, `qk_l2_clip_threshold`
22.627416997969522, 1M token context, and a **vision tower** (it is `image-text-to-text`, not text-only).

Provenance to record next to the source, in the same pass as the run: base repo id + revision
`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, abliteration config, dagul host, and a `sha256` of every file
in the BF16 tree. The source tree is the reference the two legs are diffed against.

---

## 3. GGUF leg (llama.cpp)

### 3.1 Pin — do not float

llama.cpp has **native** Inkling 2 support, text *and* vision: `src/models/inkling2.cpp`,
`src/models/inkling2-loop.cpp`, `src/models/dspark.cpp`, and the converter registers
`Inkling2LoopForConditionalGeneration` (`convert_hf_to_gguf.py:292`).

Pin: **`2881150433e320c3167fd54745d37b993863da2c`** — "model : expand Inkling 2 tau after embeddings
(#33186)", 2026-11-28T10:09:28Z. The newest Inkling change at check date.

Release `v1.1.0` (2026-11-26) **does** already contain the architecture (`src/models/inkling2-loop.cpp`
present at the tag, converter registers the arch) but predates the #33186 tau fix. Use the commit, not the
tag, until a later release passes it.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp && git checkout 2881150433e320c3167fd54745d37b993863da2c
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF
cmake --build build --target llama-quantize llama-cli llama-tokenize -j
python3 -m venv venv && ./venv/bin/pip install -r requirements/requirements-convert_hf_to_gguf.txt
```

### 3.2 Convert the text backbone to BF16 GGUF

```bash
./venv/bin/python convert_hf_to_gguf.py \
  --outtype bf16 \
  --outfile /out/Inkling-2-Mini-heretic-bf16.gguf \
  /src/abliterated-bf16
```

### 3.3 The dequant trap — `--outtype` decides it

`Inkling2Model.dequant_model()` sets `_preserve_nvfp4 = (ftype == GUESSED)`
(`conversion/inkling2.py:111`). `--outtype` defaults to `auto`, which maps to `GUESSED`:

- `--outtype auto` on the **upstream** checkpoint → the NVFP4 expert blocks are **repacked and kept
  quantized** (a native-NVFP4 GGUF; this is how `ggml-org/Inkling-2-Mini-GGUF` ships its `NVFP4.gguf`).
- `--outtype bf16` → `dequant_model()` runs and the experts come out **dense BF16**.
- A BF16 source (our abliteration output) has floating-point experts with no `_scale` companions, so
  `dequant_model()` skips them outright (`conversion/inkling2.py:145-148`) — either flag yields BF16.

**Rule: our BF16 source always uses `--outtype bf16`.** One BF16 for both legs, never a NVFP4 source for
the MLX leg.

The converter refuses loudly rather than silently mis-scaling: missing companion tensors, a wrong
`weight_scale_format` (must be `amax_denominator`), a non-`(1,16)`/`(1,32)` block shape, or a non-finite
dequantized weight are all hard errors (`conversion/inkling2.py:149-207`).

### 3.4 Vision and the draft heads are separate files

The text conversion logs `converting the text backbone only; vision and MTP tensors are skipped`
(`conversion/inkling2.py:125`). Run them as their own passes, same source dir:

```bash
# vision projector -> mmproj-*.gguf (prefix added automatically)
./venv/bin/python convert_hf_to_gguf.py --mmproj --outtype f16 \
  --outfile /out/mmproj-Inkling-2-Mini-heretic.gguf /src/abliterated-bf16

# MTP head (optional; only if the artifact should serve speculative decoding)
./venv/bin/python convert_hf_to_gguf.py --mtp --outtype bf16 \
  --outfile /out/mtp-Inkling-2-Mini-heretic.gguf /src/abliterated-bf16

# DSpark drafter (alternative to MTP; --mtp/--dspark/--no-mtp are mutually exclusive)
./venv/bin/python convert_hf_to_gguf.py --dspark --outtype bf16 \
  --outfile /out/dspark-Inkling-2-Mini-heretic.gguf /src/abliterated-bf16
```

### 3.5 Quantize

Loop tensors must stay F32 — the converter forces it, and `llama-quantize` must not undo it:
`loop_msg_query.weight`, `*_ctrl_down.weight`, `*_ctrl_gain.weight`, `*_ctrl_forget.weight`
(`conversion/inkling2.py:369-372`).

```bash
./build/bin/llama-quantize \
  --imatrix /out/imatrix.gguf \
  /out/Inkling-2-Mini-heretic-bf16.gguf \
  /out/Inkling-2-Mini-heretic-Q8_0.gguf Q8_0
```

Ship BF16 + one working quant (Q8_0 for fidelity, Q4_K_M only if size demands it). Requantizing an
already-quantized file needs `--allow-requantize` and costs quality — quantize from the BF16 GGUF.

---

## 4. MLX leg (mlx-lm)

### 4.1 Pin — the released package does NOT work yet

`mlx-lm` on PyPI is **0.32.2** (latest at check date) and has **no `inkling2` model**: the repo tree
contains only `iquestloopcoder`, and `model_type: inkling2_loop` has no registered implementation.

Support lives in **PR ml-explore/mlx-lm#2086** ("Add Inkling 2 Mini model"), **still open and a draft** at
check date — 8 commits, 15 files, +2358/−16, updated 2026-11-27, `mergeable_state: unstable`, stacked on
#2061. Head commit to pin:

**`e2b5bbd3bd9d186dea895e60802aa765e70b9d93`** (branch `jundot:inkling2-mini`).

```bash
python3 -m venv venv-mlx
./venv-mlx/bin/pip install "git+https://github.com/ml-explore/mlx-lm.git@e2b5bbd3bd9d186dea895e60802aa765e70b9d93"
```

The PR adds `mlx_lm/models/inkling2/{config,layers,model,vision,processor,checkpoint,kernels}.py` and its own
tests. It handles the raw NVFP4/MXFP8 checkpoint (`checkpoint.py` carries the E2M1/E4M3 dequant tables) and
includes the **vision tower**; **DSpark is not included** (PR body). Tensor parallel works; pipeline
parallel does not.

### 4.2 Convert

```bash
# BF16 MLX (from our BF16 source)
./venv-mlx/bin/python -m mlx_lm.convert \
  --hf-path /src/abliterated-bf16 \
  --mlx-path /out/Inkling-2-Mini-heretic-mlx-bf16 \
  --dtype bfloat16

# 4-bit affine for Metal (the shipping quant)
./venv-mlx/bin/python -m mlx_lm.convert \
  --hf-path /src/abliterated-bf16 \
  --mlx-path /out/Inkling-2-Mini-heretic-mlx-4bit \
  -q --q-bits 4 --q-group-size 64 --q-mode affine
```

`mlx_lm.convert` also takes `--q-mode {affine,mxfp4,nvfp4,mxfp8}` and
`--quant-predicate {mixed_2_6,mixed_3_4,mixed_3_6,mixed_4_6}` if a mixed-bit recipe is wanted later.
The MLX port of the *base* model used 4-bit affine group-size 64 with the vision tower left in bf16 and the
router in f32 (`mlx-community/Inkling-2-Mini-4bit`, revision `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`)
— match that shape unless we have a reason not to.

---

## 5. Manifest, naming and repo shape (prep, not publish)

**Namespace — settled by dani 2026-11-28, do not reopen.** Artifacts ship under the **`dakeldani` HF
account, no org**, one repo per model, id **`dakeldani/<Base>-heretic`**; the `-heretic` suffix stays
(the Hub tag `other=heretic` is how the ecosystem finds these models). Never `filibustero/…` and never
`heretic-org/…` for our own ids — `heretic-org/…` stays a *link* to upstream. This section was written
before that call, so every id below is the corrected form; stage 2's `docs/fili-identity-inventory.md`
§7 is the decision record.

For this artifact: base `thinkingmachines/Inkling-2-Mini` @
`c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (checked 2026-11-28, ungated) → repo
**`dakeldani/Inkling-2-Mini-heretic`**.

```
dakeldani/Inkling-2-Mini-heretic        # HF tree + model card + LICENSE + manifest
  gguf/Inkling-2-Mini-heretic-bf16.gguf
  gguf/Inkling-2-Mini-heretic-Q8_0.gguf
  gguf/mmproj-Inkling-2-Mini-heretic.gguf
  mlx-bf16/    mlx-4bit/                          # MLX trees as directories
  MANIFEST.json                                   # per-file sha256 + bytes + the pins from §3.1/§4.1
```

`.gitattributes` before the first commit, or the GGUF files land as plain blobs:

```
*.gguf filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
```

The model card must carry: base repo id + revision, what abliteration changed and with which config,
the licence (Apache-2.0 text + attribution), the exact conversion pins from §3.1 and §4.1, the two-format
statement, and the check date. Every claim on the card is one we measured.

Hub operations use the **hf-cli skill**; credentials arrive on the secure card, never pasted into chat.
Measure and record real throughput on every transfer (MB/s, with the date) — no transfer is "fine".

---

## 6. Verification gates — every artifact, both legs

Verified by a member who did not do the work. All of these run before dani sees a publish button.

| # | check | command / method |
|---|---|---|
| 1 | file set + sizes match the manifest | `sha256sum` on both sides, byte counts compared |
| 2 | GGUF parses and carries the loop params | `python gguf-py/gguf/scripts/gguf_dump.py -m model.gguf`; assert `inkling2_loop.loop.{start,end,count,gate_rank,varying}` = 6/18/3/64/false |
| 3 | loop + ctrl tensors are F32, not quantized | dump tensor list, grep `loop_msg_query` / `_ctrl_` dtypes |
| 4 | tokenizer parity, HF vs llama.cpp | same fixed string through the HF tokenizer and `llama-tokenize`; ids must match exactly (vocab 201024, tiktoken BPE, `ignore_merges` set) |
| 5 | GGUF loads and generates | `llama-cli -m model.gguf -p "..." -n 32` (Metal build) |
| 6 | mmproj loads | `llama-cli`/`llama-mtmd-cli` with `--mmproj` + one image |
| 7 | MLX loads and generates | `mlx_lm.generate --model <mlx-dir> -p "..." -n 32` |
| 8 | MLX vision path | `mlx_lm.server` + an `image_url` message part |
| 9 | abliteration actually survived | refusal probe against the same prompts used on the base (the fidelity gate) |
| 10 | both legs answer identically | greedy decode, same prompt, GGUF vs MLX — first 32 tokens compared |

A red gate stops the prep; nothing is "probably fine".

---

## 7. What was executed here vs. what runs on dagul

Executed on the Mac (CPU/network only), 2026-11-28, as a rehearsal of this doc — pins, toolchain, and the
source download, all on the real architecture:

```
$ git -C llama.cpp rev-parse HEAD
2881150433e320c3167fd54745d37b993863da2c
$ cmake --build build --target llama-quantize llama-cli -j 8
[100%] Built target llama-cli                                        # exit 0
$ ./build/bin/llama-cli --version
version: 1.1.0-dev (build 188, commit 2881150)
built with AppleClang 21.0.0.21000401 for Darwin arm64
$ ./build/bin/llama-quantize --help | head -1
usage: ./build/bin/llama-quantize [--help] [--allow-requantize] [--leave-output-tensor] [--pure] [--imatrix] ...
$ python -m venv venv-mlx && ./venv-mlx/bin/pip install "git+...@e2b5bbd3..."
$ ./venv-mlx/bin/python -c "import mlx_lm, mlx_lm.models.inkling2 as m; print(mlx_lm.__version__, m.__file__)"
0.32.3.dev28+ge2b5bbd3b .../mlx_lm/models/inkling2/__init__.py       # PR branch really has the arch
```

`convert_hf_to_gguf.py` at the pin registers the arch and exposes the flags this doc uses
(`grep -n` on the pinned tree): `:292` the `Inkling2LoopForConditionalGeneration` branch,
`:60 --outtype`, `:117 --mmproj`, `:121 --mtp`, `:138 --dspark`.

**Source download verified against the Hub's own hashes** — not the recipe's manifest. The released
checkpoint was pulled at the revision above and every large file matched its `lfs.oid`, `config.json`
matched its git blob oid, all byte-for-byte:

```
$ shasum -a 256 model-00001-of-00001.safetensors mtp.safetensors
65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1  model-00001-of-00001.safetensors
7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2  mtp.safetensors
$ # vs Hub paths-info lfs.oid  -> both identical
$ git hash-object config.json
e6c170c3fb666c50e3b509493b6b7a8f948b7d15      # == Hub git oid
```

Measured transfer: **20,191,643,335 B in ~4 min ≈ 84 MB/s**, unauthenticated Hub, Mac → xet CDN
(2026-11-28). Record it; every later transfer is compared against it.

The `--outtype bf16` conversion of that checkpoint is running at time of writing (26.4B → ~53 GB GGUF,
CPU). Its GGUF metadata dump goes in here when it lands; gates 5–10 still need dagul or a Metal box.

---

## 8. Flags for dani (one line each)

1. **Namespace** — settled 2026-11-28: `dakeldani/<Base>-heretic`, no org, suffix kept (§5); this
   artifact is `dakeldani/Inkling-2-Mini-heretic`. Nothing for dani to decide here unless it breaks.
2. **MLX depends on an open draft PR** (#2086). Pinning the commit is safe today; if it merges, re-pin to
   a release and re-verify — the leg is not on a published `mlx-lm` yet.
3. **Artifact set is wider than one file per format**: this model is multimodal with an MTP head, so GGUF
   needs a separate `mmproj`, and MTP/DSpark are further optional files. Confirm the shipping set before prep.
4. **The source is a dequant**, not an original BF16 release — the abliteration must run on a BF16 tree,
   and the base's own NVFP4/MXFP8 error is inherited. Worth one line on the model card.
