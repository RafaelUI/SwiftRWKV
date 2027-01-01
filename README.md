# SwiftRWKV

On-device **RWKV-7** training and inference for the Apple ecosystem
(iOS · iPadOS · macOS · visionOS), built on
[MLX](https://github.com/ml-explore/mlx) and a custom Metal **WKV-7** kernel.

RWKV-7 is a linear-attention (RNN-style) language model: constant memory per
generated token and no quadratic attention, which makes it a good fit for running
*and adapting* models directly on a phone or Mac. SwiftRWKV exposes one canonical
backbone (`X070Backbone`, a faithful port of official RWKV-7 "Goose" x070) and
builds inference, generation, embeddings, reranking and several ways of
adapting a model on top of it — over a dense base or a quantised `.rwkvq` one.

```swift
import RWKVGen
import MLX

let weights = try loadArrays(url: modelURL)                 // x070-named safetensors
let bb = X070Backbone(weights: weights,
                      cfg: X070Config(nLayer: 12, nEmbd: 768, headSize: 64, vocab: 65536))
let tok = WorldTokenizer(vocabURL: vocabURL)!

// Greedy by default — a package that answers differently on every run
// cannot be debugged.
let out = bb.generate(prompt: "The capital of France is",
                      maxTokens: 64, tokenizer: tok)
print(out.text)
```

## Features

- **Text generation** — `generate(prompt:maxTokens:config:onToken:)` with
  temperature, top-k, top-p and repetition penalties, seeded and reproducible,
  streaming with stop strings and cancellation; the sampler can run entirely on
  the GPU. Greedy by default.
- **Tokenizers** — the RWKV World vocabulary, and HuggingFace `tokenizer.json`
  (byte-level BPE, checked id for id against `tokenizers`) for models with their
  own vocabulary; everything takes `any RWKVTokenizer`.
- **Batched decode** (opt-in) — several generations in one pass per token,
  up to 3.4× the throughput at 8 rows (`generateBatch`).
- **Inference** — a parallel pass for whole sequences and a recurrent one with
  O(1) memory per token; prefill uses the parallel pass and is measured 94×
  faster than folding the prompt token by token (1024 tokens, debug build).
- **Reranking** — a cross-encoder head over backbone state, with a state cache,
  listwise training (resumable after an interruption, bit-identically) and an
  indexed serving path; caches record the attached initial state and refuse
  another one.
- **Embeddings** — pooling, a trainable head, contrastive losses, GradCache,
  retrieval metrics, and a curriculum runner that writes a report after every
  stage and resumes after a crash; an attached state can apply to every text or
  to queries only.
- **Quantised `.rwkvq` base** — the format from
  [rwkv-quant](https://github.com/RafaelUI/rwkv-quant), opened directly with
  `X070Backbone.load(fromRwkvq:)` — no dense checkpoint needed — with fused
  Metal dequantisation (an `export_mlx` sidecar is an optional cache, and
  self-contained only when it is a full export); inference, reranking and
  embeddings run on it unchanged, and it can be trained over — adapters, the
  top layers (unpacked to dense, the bottom stays compressed) or a state.
- **LoRA / QLoRA fine-tuning** — for larger models (≈600M+); 4/8-bit quantized
  base or a `.rwkvq` one.
- **Top-layer training** — full-weight training of the top N layers for smaller
  models (≤400M), where adapters carry too few parameters; also over a `.rwkvq`
  base. The classic path (`X070PartialFinetune`) caches the frozen lower stack
  on disk and trains on the shared trainer, reproducibly with a seed.
- **State-tuning** — the base frozen, only the initial state of the recurrence
  trained (0.1B: 0.59 M numbers), kept in its own file with a fingerprint of the
  base; a trained state and a folded prompt are one pluggable object. Early
  stopping on held-out loss, export to and import from RWKV-PEFT `.pth`, and
  weight streaming for training in little memory (1.5B over `.rwkvq`: 1.58 GB).
- **Pre-training from scratch** — x070 initialisation, `.bin` token streams, a
  shared trainer with LR schedules and resumable checkpoints.
- **Custom Metal WKV-7 kernel** — forward + a hand-written differentiable
  (gradient-checkpointed) backward, verified bit-exact against a reference;
  dedicated decode kernels for one token.
- **Memory-bounded training** — backward block by block (one block in memory,
  the same gradient), rows of a batch through the body in pieces, block inputs
  recorded with a stride; fp32 trainable weights over a bf16 (dense) or fp16
  (`.rwkvq`) base.

## Requirements

iOS 17 / iPadOS 17 / macOS 14 / visionOS 1 · Apple Silicon GPU · Swift 5.10+ ·
`mlx-swift` ≥ 0.31.4 (resolved automatically). The kernel runs on the Metal GPU —
use a real device or macOS, not the iOS Simulator.

## Installation

Swift Package Manager:

```swift
dependencies: [
    .package(url: "https://github.com/RafaelUI/SwiftRWKV", from: "0.5.1"),
],
targets: [
    .target(name: "YourApp", dependencies: [
        .product(name: "RWKVGen", package: "SwiftRWKV"),
        // and, if you need them:
        // .product(name: "RWKVRerank",    package: "SwiftRWKV"),
        // .product(name: "RWKVEmbedding", package: "SwiftRWKV"),
        // .product(name: "RWKVQuant",     package: "SwiftRWKV"),
    ]),
]
```

Or in Xcode: **File → Add Package Dependencies…** → paste the repo URL.

CI builds the library, executables and tests on a clean machine with Xcode 26.3
(Swift 6.2); development is on newer Xcode. Tests need Apple Silicon with Metal.

The latest tag is `0.5.1`: **the backward WKV kernel of training is v3**
(`wkv7BackwardV3`, a port of rwkv-metal 0.5.1). A column of the state is split
across 4 lanes of one SIMD group, with `simd_shuffle_xor` reductions, instead of
one thread holding three 64-float arrays, which spilled registers. The
differentiable WKV, forward and backward, over 24 layers at the 1.5B shape:
229 → 105 ms at T 512, 936 → 405 ms at T 2048 (M4 Air, release, arms
alternating in one process). A whole QLoRA step of 1.5B at T 512 gains 3.7 %
(the backward pass of the projections is now most of it), LoRA on text 2–3 %;
held-out loss is the same (two seeds, equal within 0.001). Only the summation
order changes — 1–2e-7 against v2. The forward kernel is unchanged on purpose:
the training pass stays bit-identical to the frozen one, which the state cache
relies on. Inference is not affected. `wkv7BackwardV3 = false` restores v2.

`0.5.0` brought two changes of default arithmetic and one of decode speed —
each with a switch back:

- **The WKV decay `w` is computed in float32** (`wkvDecay = .inKernel`), as
  the official kernel and rwkv-metal 0.5.0 do; before, it was rounded to the
  model dtype, which in bfloat16 made ~40 % of the decays exactly 1.0. Float32
  models are unaffected; on bfloat16 the logits move by ~2e-3 relative.
  `wkvDecay = .rounded` restores the previous arithmetic (for adapters and
  states trained with it). See "The decay `w` is computed in float32" in
  `docs/Inference.md`.
- **The FFN value projection of a `.rwkvq` model skips zero inputs on
  decode** (`sparseValue: true` at load, `sparseValueDecode`): its input
  relu(key)² is 85–88 % zeros, and the value matrix is held by input channel
  (the same bytes, relayouted while reading, instead of the file's layout).
  Decode, M4 Air: `compression` 1.5B 12.5 → 10.6 ms/token (−16 %), 2.9B
  24.2 → 19.4–20.0, 7B 50.7–51.2 → 44.7; `reduction` 0.4B 6.25–6.30 →
  5.74–5.78. Memory, load peak and prefill do not change (prefill and
  training dequantise bit-for-bit as before); decode logits move by the
  summation order, KL 2–4e-7, perplexity unchanged. `sparseValue: false`
  keeps the previous layout and kernel.
- **The short-pass threshold of `compression`** (prompts of a few tokens run
  through the decode kernels) is min(12, D / 160) rows, at least 4 — measured
  where the kernels stop beating dequantise-and-matmul.

Also: a state file of RWKV-PEFT written by rwkv-metal 0.5.0
(`save_official_state`, fp32 and bf16) reads bit-for-bit with
`StateFile.importPEFT`, and the file `exportPEFT` writes reads bit-for-bit
there; checked by `PEFTStateMetalTests`.

`0.4.2` added, without changing default behaviour (outputs bit-identical to
`0.4.1` unless you opt in):

- **Chunked prefill with a per-layer barrier** (`prefillChunkTokens`):
  peak memory no longer grows with the prompt. On 2.9B `.rwkvq` a
  2048-token prompt in one pass adds 2.1 GB; in 256-token chunks it adds
  0.41 GB, the same as for 4096 tokens, at −10 % prefill speed. The model
  does not change (logits move by rounding, ~4e-4 relative in fp16).
- **`enableLowMemoryMode(chunkTokens:bufferCacheLimit:)`**: chunks plus a cap
  on MLX's buffer cache (process-wide, 256 MB by default), so the prefill peak
  does not stay in the process for the whole reply.
- **`PrefixStateCache` and `resume(_:from:checkpoints:state:)`**: snapshots of
  the state at token prefixes, so a chat turn reads only what is new instead
  of the whole history. The cache is thread-safe.

See "Long prompts and chats" in `docs/Inference.md`.

`0.4.1` fixed one behaviour of `0.4.0`:

- **`prefill` continues the state it is given** (and so does
  `generate(…, state:)`). Up to `0.4.0` it overwrote `state`, so a second
  conversation turn started from scratch and the history was silently lost.
  A state of all zeros (`RWKVState(cfg:)`) or exactly `startState()` is the
  start of a sequence and gives bit-identical output to `0.4.0`; code that
  creates a fresh state per request is unaffected. Code that reused one state
  across unrelated prompts and relied on the overwrite must now start from a
  fresh state. See `docs/Inference.md`.

Changes since `0.3.0` that need attention when upgrading:

- **The WKV output is cast to the compute type by default on a dense base**
  (`castWKVOutputToComputeDType`; on the `.rwkvq` norm path it stays off):
  decode ×2.8 on 0.1B for +0.09 % perplexity, numbers move by ~1e-2 relative.
  Set the flag to `false` for the previous arithmetic.
- **Checkpoints and caches record their base** (`base_fingerprint`): a reranker
  or embedding head, LoRA adapters, a pair cache or a serving index made on
  another base is refused (`RerankerError.otherBase`,
  `EmbeddingCheckpointError.otherBase`, `LoRA.LoadError.otherBase`;
  `allowOtherBase: true` to load anyway). Files without the key are not
  checked. A reranker training checkpoint (`checkpoint:`) from before no longer
  resumes.
- **Tokenizers are a protocol** (`RWKVTokenizer`): everything that took a
  `WorldTokenizer` takes `any RWKVTokenizer` — passing a `WorldTokenizer`
  still compiles; code that read `.tokenizer` as a `WorldTokenizer` needs a cast.
- **State-tuning defaults**: gradient clipping at 1.0 and the WKV-output cast
  during training (see [docs/state-tuning.md](docs/state-tuning.md)).
- New: `BPETokenizer`, `generateBatch`, early stopping, RWKV-PEFT `.pth`,
  weight streaming.

## Project layout

```
Sources/
├── RWKVKernel/                  # custom Metal WKV-7 kernels (low-level)
│   ├── WKV7.swift               #   forward + chunk forward + constants (CHUNK=16, HEAD_SIZE=64)
│   ├── WKV7Step.swift           #   single-token step, boundary state
│   ├── WKV7DecodeKernels.swift  #   decode: one-token WKV step and tmix tail in one launch
│   ├── WKV7Train.swift          #   differentiable checkpointed backward (CustomFunction)
│   ├── WKV7Reference.swift      #   naive recurrent DPLR — autograd ground-truth for tests
│   └── Ablation.swift           #   subtractive ablation of a training step (instrument)
├── RWKVQuant/                   # .rwkvq quantised base (independent of the backbone)
│   ├── RwkvqFile.swift          #   reading .rwkvq directly
│   ├── RwkvqSidecar.swift       #   the opened base (from .rwkvq or an export_mlx sidecar), manifest, naming
│   ├── RwkvqFullConvert.swift   #   the whole x070 weight dictionary from a full export
│   ├── RwkvqDequant.swift       #   fused Metal dequantisation, one launch
│   ├── RwkvqNative.swift        #   repacking into MLX's native quantised container
│   ├── RwkvqSb6Sparse.swift     #   FFN value by input channel: sparse decode kernel, relayout, dequant
│   ├── RwkvqSymSparse.swift     #   the same for sym-6 (reduction)
│   └── RwkvqSb6GEMV / SymGEMV / SymRows.swift   # projection kernels per preset
├── RWKVGen/                     # backbone, inference, generation, training
│   ├── X070Backbone.swift       #   canonical RWKV-7 backbone + split + training hooks
│   ├── RWKVBlock.swift          #   one block, shared by the backbone and the rerank head
│   ├── RWKVBatchState.swift     #   batched boundary state, masks, right-padding
│   ├── InitialState.swift       #   pluggable initial state, state-tuning, state files
│   ├── X070Generation.swift     #   RWKVState + prefill / step (streaming)
│   ├── Sampling.swift           #   SamplingConfig, seeded sampler, penalties
│   ├── GPUSampler.swift         #   the same sampler without a CPU read per token
│   ├── Generate.swift           #   generation loop: stop conditions, byte-safe streaming
│   ├── WorldTokenizer.swift     #   RWKV World trie tokenizer
│   ├── BPETokenizer.swift       #   HuggingFace tokenizer.json (byte-level BPE), RWKVTokenizer protocol
│   ├── RwkvqBase.swift          #   attaching a .rwkvq base to an already-loaded dense backbone
│   ├── RwkvqStandaloneLoad.swift#   a backbone from one .rwkvq file, no dense file needed
│   ├── LoRA.swift               #   LoRA/QLoRA spec, add/merge/save/load, base quantization
│   ├── LoRAFinetune.swift       #   LoRA training loop (LM objective)
│   ├── X070PartialFinetune.swift#   N-layer partial fine-tune (boundary cache + train)
│   ├── Checkpoint.swift         #   gradient-checkpoint primitive
│   └── Training/                #   shared trainer, LR schedules, trainable sets,
│                                #   backward block by block, x070 init, token
│                                #   streams, pre-training
├── RWKVEmbedding/               # text vectors: pooling, head, contrastive losses,
│                                # GradCache, curriculum, metrics, checkpoints
├── RWKVRerank/                  # cross-encoder reranker: head over state, state
│                                # cache, listwise training, indexed serving
├── RerankRun/                   # executable rerank-run: data → cache → training → report
├── EmbedRun/                    # executable embed-run: an embedding stage or a resumable curriculum, evaluation, A/B instruments
└── DecodeBench/                 # executable decode-bench: decode and training-step benchmarks
```

Four library products. `import RWKVGen` covers inference, generation and every
training path — it links `RWKVKernel` and `RWKVQuant` itself. Import
`RWKVRerank` or `RWKVEmbedding` for those tasks, and `RWKVQuant` alone only to
read a `.rwkvq` or a sidecar without a model. `RWKVKernel` is an internal target, not a
product: the kernels are reached through `RWKVGen`. Three executables —
`rerank-run`, `embed-run`, `decode-bench` — are the runners and instruments the
numbers in the docs come from.

## Documentation

Guides live in [docs/](docs), each with examples that are compiled on every test
run (`Scripts/check_docs.sh`) so they cannot silently rot:

- **[docs/Inference.md](docs/Inference.md)** — the two passes, generation and
  sampling, streaming and stop conditions, the quantised `.rwkvq` backend, and
  the measured numbers with the conditions they were measured under.
- **[docs/Train.md](docs/Train.md)** — the shared trainer and trainable sets,
  LoRA/QLoRA (also over `.rwkvq`), N-layer partial fine-tuning, pre-training.
- **[docs/state-tuning.md](docs/state-tuning.md)** — training the initial state,
  attaching it and folding prompts, the state file and base fingerprint, and
  what it buys: quality, transfer between a model and its `.rwkvq` files, cost.
- **[docs/reranker.md](docs/reranker.md)** — data, state cache, training the
  head, layer sweeps, serving.
- **[docs/Embedding.md](docs/Embedding.md)** — pooling, heads, losses,
  GradCache, curriculum, metrics, memory of a training step, training over a
  `.rwkvq` base, a state in place of the instruction.

Design decisions and their reasoning are in
[ARCHITECTURE.md](ARCHITECTURE.md); the working log of what is measured, what
is missing and what was tried and rejected is in
[NEXT_SESSION.md](NEXT_SESSION.md).

## Status

Experimental, but validated end to end on real models rather than on toys —
RWKV-7 World 0.1B, g1d 0.1B / 0.4B dense and as `.rwkvq`, and 1.5B / 2.9B for
inference; state-tuning on 1.5B. 694 tests, plus mutation suites that deliberately break the code and
require the tests to notice — the interesting failures in this problem are
silent, so "the tests pass" is not by itself evidence.

What is checked: WKV-7 kernel parity (bit-exact against a reference), the
hand-written backward against autograd, logits parity with the Python
implementation on real weights, the recurrent decode against the parallel pass
(7.4e-7 relative), the partial-fine-tune split (Δ = 0), `.rwkvq` dequantisation
bit-for-bit against a Python reference, gradients of the block-by-block
backward and of the state against autograd, state files and base fingerprints
against the rwkv-metal reference, and end-to-end fine-tuning runs.

API may still change before a stable release.

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

*SwiftRWKV — ImpulseLeap / Alexei Goncharov · <https://www.impulseleap.com>*
