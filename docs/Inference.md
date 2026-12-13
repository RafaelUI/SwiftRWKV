# Inference

Running a trained RWKV-7 model: text generation, reranking, embeddings, and
the quantised `.rwkvq` backend that all three can sit on.

The four sections are independent to read but share one backbone and one
weight-access path. That sharing is the point of this page: the interesting
failures happen where a task-specific path diverges from the common one.

**About the numbers.** Everything measured below was taken on RWKV-7 World
0.1B (L=12, D=768) on Apple silicon unless stated otherwise. Code examples are
compiled by `Scripts/check_docs.sh`; it does **not** re-verify the numbers.

**Timings marked *(debug build)* are not what you will see.** They were taken
under `swift test`, which builds unoptimised, and on a dispatch-heavy workload
that costs a lot. Worse, it does not cost a *constant* amount: on the two
branches of the decode loop measured below, debug inflated one by 2.2x and the
other by 5.0x. Debug numbers therefore cannot be rescaled — they can only be
replaced. The one figure below taken in release is labelled as such.

Task-specific detail lives in [reranker.md](reranker.md) and
[Embedding.md](Embedding.md); this page covers the inference side of each.

---

## Two ways through the model

Everything here is one of two passes.

**Parallel** — `body(ids)` over a whole sequence at once. Used for prefill,
for encoding pairs, for embedding a text. Throughput-oriented; memory scales
with sequence length.

**Recurrent** — `step(id, state:)`, one token at a time carrying `RWKVState`.
Used for generation. Constant memory per step regardless of how much came
before, which is the property RWKV exists for.

They compute the same function and are held together by a test: measured
**7.4e-7** relative on logits, and the same top-1 token. Not zero, and it
cannot be — the two use different kernels — but far below anything that
changes an argmax.

```swift-helper
func loadBackbone(_ path: String) throws -> X070Backbone {
    let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
    let weights = try loadArrays(url: url)
    // Geometry is derived from weight shapes. There is simply no
    // configuration here that could be specified incorrectly.
    let nLayer = weights.keys.compactMap { k -> Int? in
        guard k.hasPrefix("blocks.") else { return nil }
        return Int(k.split(separator: ".")[1])
    }.max().map { $0 + 1 } ?? 0
    let cfg = X070Config(nLayer: nLayer,
                         nEmbd: weights["ln_out.weight"]!.shape[0],
                         headSize: weights["blocks.0.tmix.k_k"]!.shape[1],
                         vocab: weights["head.weight"]!.shape[0])
    return X070Backbone(weights: weights, cfg: cfg)
}
```

---

## Decode: generating text

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
guard let tok = WorldTokenizer(
        vocabURL: URL(fileURLWithPath: "rwkv_vocab_v20230424.txt")) else {
    fatalError("cannot read vocabulary")
}

let result = base.generate(prompt: "The capital of France is",
                           maxTokens: 32, tokenizer: tok)
print(result.text, result.tokens.count, result.stopReason)
```

A model with its own vocabulary (ru60m and other models trained from scratch)
comes with a HuggingFace `tokenizer.json`; `BPETokenizer(tokenizerURL:)` reads
it, and everything that takes a tokenizer — generation, the embedder, the
reranker, token streams — takes `any RWKVTokenizer`, so either kind works.
`loadTokenizer(_:)` picks the kind by file (`.json` — BPE, otherwise a World
vocabulary). The BPE tokenizer is byte-level BPE as GPT-2 defines it and is
checked id for id against `tokenizers` (1540 texts, 705 thousand tokens);
anything it cannot reproduce exactly — a post-processor, other normalisers or
pre-tokenisers, dropout, byte fallback — is refused at load rather than
approximated. Special tokens are skipped in `decode` and in streamed output,
as in `tokenizers`.

The World tokenizer walks a flat prefix tree — a dense 256-way table for nodes
with many children, a short sorted list for the rest. M4, release, 12.5 MB of
Russian and English text (7234 texts, 2.76 million tokens, identical ids in
every implementation), best of three, processes interleaved, no swap:
**126 MB/s** against 43.7 before the flat tree, and 48 MB/s for the Rust
tokenizer from Python (`pyrwkv-tokenizer`, the conversion from Python strings
included), 9.4 for the Python reference. Strings that are bridged `NSString`s
(from `JSONSerialization`, for example) cost a conversion to UTF-8 first —
0.16 s on this corpus, more than the encoding itself; read text as native Swift
strings where speed matters (`decode-bench --tok-bench`).

The BPE tokenizer on the same corpus with `tokenizer_ru16k.json`: 22.4 MB/s
against 6.1 MB/s for `tokenizers` called text by text from Python, with
identical ids for all 3.77 million tokens — a second parity check, on a corpus
seventeen times the size of the fixture.

That is the whole surface for the common case. `generate` defaults to **greedy**
decoding — `SamplingConfig()` has `temperature = 0` — because a package that
produces different text on every run by default cannot be debugged.

Underneath it are the two primitives, and they remain public:

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")

var state = RWKVState(cfg: base.cfg)
var logits = base.prefill([1, 2, 3], state: &state)
for _ in 0 ..< 32 {
    let id = logits.argMax().item(Int.self)
    logits = base.step(id, state: &state)
}
```

`prefill` folds the prompt and returns the logits of its last token; `step`
advances by a single token. Both **continue** `state`: `prefill` appends its
tokens to whatever `state` has already absorbed, so the second turn of a
conversation is `prefill(newTurn, state: &state)` (or `generate` with that
state), not the whole history again. A state of all zeros
(`RWKVState(cfg:)`, any dtype) or exactly `startState()` is the start of a
sequence: `prefill` then begins from the attached initial state
(`base.initialState`) if there is one. Tests hold the continued `prefill`
against `step` token by token from the same state, and require the start
states to give bit-identical output to the start path. (Up to and including
v0.4.0 `prefill` overwrote `state`, so a second turn silently started from
scratch.) `RWKVState` holds the WKV state and the
token-shift buffers for every layer — nothing else is needed to continue,
which is why generation is O(1) in memory per step. A test holds that greedy
`generate` produces token-for-token the same sequence as this hand-written
loop; that is what keeps the convenience API from drifting into a second
implementation.

### Prefill is a parallel pass, not a loop of steps

A prompt is known in full before anything is generated, which is exactly the
case the parallel pass exists for. So `prefill` runs `bodyWithState` — the
same pass the reranker's prefix cache is built on — and converts the batch
state it returns into the single-sequence `RWKVState` that `step` continues
from.

The difference is not marginal. Measured on 0.1B, swap unmoved either side:

| prompt | recurrent | parallel | speed-up |
|---|---|---|---|
| 16 | 493 ms | 50 ms | 9.8× |
| 64 | 1728 ms | 70 ms | 24.9× |
| 256 | 6975 ms | 155 ms | 44.9× |
| 512 | 14249 ms | 171 ms | 83.5× |
| 1024 | 30262 ms | 321 ms | 94.4× |

The recurrent path sits at a flat ~29.6 ms per token — the same cost as
generating one. The parallel path falls from 3.1 ms/token at length 16 to
0.31 ms/token at 1024, because its fixed startup (twelve layers of kernel
launches) is amortised. A 1024-token prompt went from half a minute to a
third of a second.

The token-by-token version is still there as `prefillRecurrent`, and it is
kept deliberately: it is the reference the fast path is checked against.
Tests compare the two on the last-token logits, on the state layer by layer,
and on sixteen tokens of greedy continuation. Comparing only the logits would
not be enough — logits are read from the network's output and do not depend
on the token-shift buffers at all, so a prefill that dropped them would return
a correct next token and a broken continuation.

`RWKVState.vFirst` is left `nil` after a parallel prefill, and nothing is lost
by that. In x070 `v_first` is not a running value: layer 0 recomputes it at
every position and the layers above consume it at that same position, so it
never crosses a call boundary. A test asserts this directly — clearing
`vFirst` before a `step` changes the logits by exactly zero.

Greedy decoding is deterministic, and a test holds that too: the same prompt
yields the same continuation, and a *different* prompt yields a different one.
The second half matters — without it the test would pass for an implementation
that ignored the prompt entirely.

### Sampling

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
guard let tok = WorldTokenizer(
        vocabURL: URL(fileURLWithPath: "rwkv_vocab_v20230424.txt")) else {
    fatalError("cannot read vocabulary")
}

let sampling = SamplingConfig(temperature: 1.0,
                              topK: 0,              // 0 = off
                              topP: 0.9,
                              frequencyPenalty: 0.4,
                              penaltyDecay: 0.996,
                              seed: 1234)

var state = RWKVState(cfg: base.cfg)
let out = base.generate(prompt: tok.encode("Once upon a time"),
                        config: GenerationConfig(maxTokens: 200,
                                                 stopStrings: ["\n\n"],
                                                 stopTokens: [0],
                                                 sampling: sampling),
                        tokenizer: tok,
                        state: &state) { chunk, _ in
    print(chunk, terminator: "")
    return true          // return false to cancel
}
print(out.stopReason)
```

**The same seed gives the same text.** Randomness never comes from MLX's
process-global generator — that state is shared with weight initialisation and
training, so a sampler that drew from it would make generation depend on
whatever ran before it, and would perturb a training run happening alongside.
There are two samplers, each with its own explicit stream: `generate` by
default pipelines the decode and samples on the GPU (`GPUSampler`: an MLX
*key* derived from the seed and split once per token — keyed draws do not
touch the global state), and `pipelined: false` selects the CPU `Sampler`
(a local SplitMix64). Same algorithm, different streams: a seed reproduces its
text within one of them, not across the two. See "Generation is pipelined"
below.

Two degenerate configurations are worth knowing because they are the ones
people reach for to check that the knobs are wired up at all:

| configuration | result |
|---|---|
| `temperature = 0` | argmax, and the RNG is **not** advanced |
| `temperature → 0⁺` | argmax, reached through the general selection path |
| `topK = 1` | argmax, also through the general path |
| `topP` below the mode's probability | the mode alone — never an empty set |

Neither `topK = 1` nor a tiny temperature is special-cased in the code. That
is deliberate: a short circuit would make the test "top-k = 1 equals greedy"
compare a branch against itself, which is how a test quietly stops testing
anything.

`topK` and `topP` **intersect**; they do not override one another. The
surviving candidates are always renormalised, so with `p = [0.5, 0.3, …]` and
`topP = 0.75` the two survivors are drawn at 0.625 / 0.375, not 0.5 / 0.3.

### Repetition penalties, and which one actually works

Three knobs, and they are not interchangeable.

- `presencePenalty` — subtract a constant from a token's logit once it has
  appeared.
- `frequencyPenalty` — subtract in proportion to how often it has appeared.
- `penaltyDecay` — multiply the accumulated counts by this each step, so old
  tokens fade. This is the ChatRWKV convention.
- `repetitionPenalty` — the multiplicative CTRL-style penalty: divide the
  logit if positive, multiply it if negative. Both directions lower it.

**Prefer the additive ones.** The CTRL penalty has a property that surprises
people, and it is a property of the formula rather than of this
implementation: logits are essentially `log p`, so they are almost all
negative, and once the history covers most of the candidates, multiplying
*every* logit by 3 is arithmetically the same as dividing the temperature by
3. The distribution gets **sharper**, and repetition goes **up**. Measured
here on a five-token synthetic distribution over 300 steps: 128 immediate
repeats without any penalty, **164 with `repetitionPenalty = 3`**. A test
pins this behaviour down so it is discovered once rather than repeatedly.
`frequencyPenalty` is a shift, is independent of logit scale, and reduces
repeats as expected.

### Streaming, stop conditions and state

`onToken` receives `(chunk, tokenId)` and returns `false` to stop. The chunk
may be **empty** and it may be **several characters long**, for two reasons
that both have to be handled by the loop rather than by the caller:

- World tokens are *bytes*. A single Cyrillic character is two tokens; decoding
  each token to a `String` on its own yields `?` for half of them. The loop
  emits only bytes that already form complete code points.
- If a stop string is `"\n\n"` and the first `"\n"` has already been handed to
  `onToken`, it cannot be taken back. So a tail that could still turn out to be
  the start of a stop string is held until it is settled.

Stop strings are searched across the whole byte stream, not inside the last
token — `"\n\n"` is normally two separate tokens and appears in neither of them
alone. The stop string is cut from `text`; the tokens that formed it stay in
`tokens`.

**After `generate` returns, `state` has absorbed the prompt and every token in
`tokens`**, including the one that triggered the stop. A test compares that
state against one built from scratch over the same token sequence and requires
exact equality. Without this, continuing generation from the returned state
would silently drop one token — an error that surfaces a hundred steps later
as text that is merely a bit wrong.

### Snapshots: saving a conversation and resuming it

RWKV carries the whole context in a fixed-size state, so a conversation can be
put away and resumed without feeding its history again. `RWKVState` is a value
— MLX arrays are immutable and `prefill` / `step` replace them rather than
modify them — so `let saved = state` already is a snapshot: generating further
from `state` does not touch it, and continuing from `saved` is bit-identical to
continuing from that point. To keep it across launches:

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
guard let tok = WorldTokenizer(
        vocabURL: URL(fileURLWithPath: "rwkv_vocab_v20230424.txt")) else {
    fatalError("cannot read vocabulary")
}
let url = URL(fileURLWithPath: "chat.state.safetensors")

var state = base.startState()
_ = base.generate(prompt: tok.encode("User: hi\n\nAssistant:"),
                  config: GenerationConfig(maxTokens: 64, stopStrings: ["\n\n"]),
                  tokenizer: tok, state: &state)
try StateFile.saveSnapshot(state, base: base, to: url, note: "chat 42")

// later, possibly in another process
var resumed = try StateFile.loadSnapshot(url, base: base).state
let next = base.generate(prompt: tok.encode("\n\nUser: and then?\n\nAssistant:"),
                         config: GenerationConfig(maxTokens: 64, stopStrings: ["\n\n"]),
                         tokenizer: tok, state: &resumed)
print(next.text)
```

The file is a state file (`StateFile`, kind `snapshot`): the recurrent state in
fp32 plus the model's contract and base fingerprint, so a snapshot taken on one
model is refused on another (`allowOtherBase: true` to load it anyway). The
token-shift parts are kept in the type the model computed them in and restored
to it, so the round trip is bit-exact; a test resumes a sampled, pipelined
`generate` from a file and requires the same tokens as the uninterrupted
session, for fp32, bf16 and fp16 models. The same file opens with `load` as a
batch-1 state and can be attached as an initial state (`base.initialState`) —
a snapshot of a prompt and a folded prompt are one object. What is not in the
file: sampler settings and the penalty history, which `generate` starts afresh
on every call anyway.

### Long prompts and chats: chunked prefill and a prefix cache

`prefill` reads the prompt in one parallel pass, and that pass holds the
intermediate arrays of every token at once: peak memory grows linearly with
the prompt (2.9B `.rwkvq`: about 0.7 MB per token on top of a constant
~0.4 GB; a 4096-token prompt adds 3.7 GB). `prefillChunkTokens` bounds it:
a longer prompt is read in chunks of that length, the last one holding the
remainder (1400 tokens at 512 are 512 + 512 + 376). In this mode every layer
is also evaluated before the next one is built — on a quantised base the
dense copies of several layers' matrices would otherwise be alive at once,
which is the constant ~0.4 GB — and compiled prefill is not used. The model
does not change — the whole state (WKV matrices and both token shifts)
crosses every boundary, there is no window — only the rounding order does.

Measured on 2.9B `.rwkvq`, a 2048-token prompt, separate processes, no swap:

| chunk | peak over weights | prefill speed |
|---|---|---|
| whole (`0`, default) | +2.10 GB | 400 tok/s |
| 512 | +0.66 GB | 369 tok/s |
| 256 | +0.41 GB | 346–361 tok/s |
| 128 | +0.28 GB | 320 tok/s |

The peak no longer depends on the prompt (4096 tokens at 256: +0.41 GB too). A
16-token prompt peaks at +0.15 GB in this mode against +0.42 GB in one pass,
and takes ~20 ms longer (one wait per layer). Logits differ from the whole pass by 3–4e-4 relative (fp16; KL ~1e-6),
and 200 greedy tokens were identical for every chunk size from 16 to 1024.

A chat rebuilds its prompt every turn — history plus the new message — and
without help reads the whole history again each time. A recurrent state
cannot be rewound, so `PrefixStateCache` keeps snapshots at points the next
prompt will repeat (typically the end of the history, before the assistant's
turn); `resume` restores the longest snapshot whose tokens are a prefix of the
new prompt, reads on to the requested checkpoints storing snapshots there, and
returns how many tokens the state has absorbed:

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
guard let tok = WorldTokenizer(
        vocabURL: URL(fileURLWithPath: "rwkv_vocab_v20230424.txt")) else {
    fatalError("cannot read vocabulary")
}
base.enableLowMemoryMode(chunkTokens: 512)   // chunks + a 256 MB MLX buffer cache
let cache = PrefixStateCache(capacity: 8)

func reply(_ history: String, _ question: String) -> String {
    let head = tok.encode(history + "User: \(question)\n\n")
    let ids = tok.encode(history + "User: \(question)\n\nAssistant:")
    // a snapshot only where the shorter text tokenizes to a prefix
    let points = ids.starts(with: head) ? [head.count] : []
    var state = RWKVState(cfg: base.cfg)
    let done = base.resume(ids, from: cache, checkpoints: points, state: &state)
    return base.generate(prompt: Array(ids[done...]),
                         config: GenerationConfig(maxTokens: 64, stopStrings: ["\n\n"]),
                         tokenizer: tok, state: &state).text
}
let a1 = reply("", "hi")
let a2 = reply("User: hi\n\nAssistant:\(a1)\n\n", "and then?")   // reads only a1 and the new turn
print(a2)
```

`enableLowMemoryMode(chunkTokens:bufferCacheLimit:)` sets the chunk and caps
MLX's buffer cache (256 MB by default). Freed MLX buffers otherwise stay in
the cache until `Memory.clearCache()`, so the prefill peak stays in the
process for the whole reply: after a 2048-token prompt and 64 decode steps
on 2.9B the process held 4577 MB uncapped and 2495 MB at 256 MB, with the
same decode speed (37–39 tok/s). The cap is process-wide — MLX has one
buffer cache — and the previous value is returned so it can be restored.

The cache is a class and is thread-safe: lookups and stores are serialised,
the prefill between checkpoints runs outside the lock, so one cache can be
shared by several tasks. That is about the cache, not the model: one
generation per backbone at a time, as before. Stored snapshots are
evaluated, not lazy graphs.

Prefixes are compared as tokens, not strings: the World tokenizer is greedy
longest-match, and a token may straddle the boundary of two strings. A
snapshot is a copy of references, not of data, and weighs what the state does
(2.9B: about 21 MB). It is valid only for the model object it was taken on and
in that configuration: changing weights, adapters, the attached initial state
or kernels makes earlier snapshots invisible, and they are dropped on the next
store.

### Batched decode (opt-in)

Several independent generations can share one pass per token:

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
guard let tok = WorldTokenizer(
        vocabURL: URL(fileURLWithPath: "rwkv_vocab_v20230424.txt")) else {
    fatalError("cannot read vocabulary")
}
let results = base.generateBatch(prompts: ["The capital of France is", "Two plus two is"],
                                 config: GenerationConfig(maxTokens: 32, stopTokens: [0]),
                                 tokenizer: tok)
for r in results { print(r.text, r.stopReason) }
```

`prefillBatch` runs all prompts through one parallel pass (right padding, a
mask, each row ending on its last real token) and `stepBatch` advances every
row by one token through the same pass at T = 1 with a batched state — the path
the reranker's prefix cache already uses, no arithmetic of its own. Stopping is
per row, as in `generate` (limit, stop tokens, stop strings); a row that stops
leaves the batch. Row `i` samples with seed `sampling.seed + i` through the CPU
`Sampler`; greedy rows do not depend on the seed. There is no streaming and no
cancellation — it is a path for batch work.

It is an option rather than the path of `generate` for two reasons. Memory
grows with the batch — the state of a row is L·H·S·S fp32 numbers (0.1B
2.4 MB, 1.5B 12.6 MB) plus the prefill activations. And a single row is
slower: the step runs the parallel kernel rather than the compiled recurrent
one. Its logits agree with `generate` to ~1e-6 in fp32 (tested on every row,
next to its neighbours and alone); with the WKV cast in bf16 the two paths
differ by ~1e-2, so a near-tie in greedy decoding can resolve differently.

M4, release, greedy, 32-token prompts, separate processes interleaved, two
rounds (they agree within 3 %), no swap; tokens per second over all rows,
against the same prompts one after another with `generate`:

| | one by one | batch of 1 | batch of 4 | batch of 8 | peak footprint, 8 |
|---|---|---|---|---|---|
| g1d 0.1B bf16, 64 steps | 212 | 161 | 392 (×1.85) | 682 (×3.2) | 0.74 GB against 0.50 |
| g1j 1.5B bf16, 32 steps | 29.5 | 26.2 | 57.4 (×1.95) | 101 (×3.4) | 3.80 GB against 3.23 |

(`decode-bench --batch-bench <model> --batch B --arm batch|single`.)

### What sampling costs

Measured on 0.1B, **debug build**, 64 tokens each, after warm-up (see the note
on debug timings at the top — the absolute values are inflated, the ratio is
the point):

| | ms/token |
|---|---|
| greedy | 34.30 |
| `temperature = 1`, `topP = 0.9` | 34.93 |
| the same plus `frequencyPenalty` | 35.37 |

So sampling adds roughly **0.6 ms per token, under 2%**. In isolation one
`pick` over the full 65536 vocabulary takes **1.54 ms**, of which the sort is
a small part — most of it is MLX dispatch and the synchronisation needed to
read the chosen id back. The selection itself is a GPU `argSort` plus a CPU
walk over the sorted prefix: the walk has an early exit, which masks express
only as full-width operations.

### Decode goes through the shared projection path

`step` uses the same weight access as the parallel pass, which is why it works
with a quantised backbone and applies LoRA adapters. That was not always true,
and the way it failed is worth keeping in mind:

- on a quantised backbone it **crashed** with a bare force-unwrap, because it
  read the dense weight dictionary directly while `attachRwkvq` had dropped
  the dense copies;
- with LoRA adapters attached it **silently ignored them** — a fine-tuned
  model generated as if it had never been fine-tuned. No error, plausible
  text. Measured divergence from the parallel path was over 10%; after the fix
  it is 1.1e-5.

The second is the worse failure, and it is the reason a second copy of the
arithmetic is a liability rather than an optimisation.

---

## Reranker inference

Scoring a query against candidate documents. Full detail in
[reranker.md](reranker.md); the inference-relevant parts:

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
guard let tok = WorldTokenizer(
        vocabURL: URL(fileURLWithPath: "rwkv_vocab_v20230424.txt")) else {
    fatalError("cannot read vocabulary")
}

// The text-feeding contract is read FROM the checkpoint, never from defaults.
let inf = try RerankerInference.fromCheckpoint(
    base: base, tokenizer: tok,
    head: URL(fileURLWithPath: "runs/reranker_head.safetensors"))

let docs = ["a passage about bees", "a passage about steam engines"]
for (i, score) in try inf.rank(query: "how do bees make honey", docs: docs) {
    print(docs[i], score)
}
```

Two modes: the direct path recomputes every pair in full, the indexed path
folds the "Instruct + Document" prefix once and continues it with each query.
Measured on 0.1B: **72.0 ± 0.2 ms** per prefix versus **6.1 ± 0.0 ms** per
tail, so extra candidates are nearly free once documents are folded.

The paths agree on ordering across all 640 measured pairs while differing by
6.5e-4 on the raw scores. The honest phrasing is "same ordering", not
"identical".

Scores are raw logits: comparable within one query, not across queries.

---

## Embedding inference

Turning texts into vectors to compare by cosine. Full detail in
[Embedding.md](Embedding.md).

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
guard let tok = WorldTokenizer(
        vocabURL: URL(fileURLWithPath: "rwkv_vocab_v20230424.txt")) else {
    fatalError("cannot read vocabulary")
}

let embedder = try Embedder.fromCheckpoint(
    backbone: base, tokenizer: tok,
    head: URL(fileURLWithPath: "runs/embedding_head.safetensors"))

let corpus = ["bees collect nectar", "steam engines and railways"]
let vectors = embedder.embed(corpus)
let query = embedder.embed("how is honey made").reshaped([1, -1])
print(cosineSimilarity(query, vectors).shape)
```

Each text is a separate parallel pass with no padding, so a short string
cannot be affected by a long one sharing its batch.

**A raw backbone is not an embedder.** Measured on a LitRetrieval slice, the
mean cosine between *positive* pairs (0.8619) is *lower* than between negative
ones (0.8723) — separation worse than chance — and all documents sit in a cone
with mean pairwise cosine 0.9127. Fine-tune before using this for retrieval.

---

## The `.rwkvq` quantised backend

`.rwkvq` is the checkpoint format of [rwkv-quant], a quantisation toolkit for
RWKV-7 on Apple silicon. Nothing about it is specific to generation, reranking
or embeddings — it replaces weight access underneath all three.

[rwkv-quant]: https://github.com/RafaelUI/rwkv-quant

### Loading a `.rwkvq` directly

A `.rwkvq` is self-contained: a safetensors archive whose metadata carries the
manifest, holding every tensor of the model. One call builds the backbone from
it — no dense checkpoint, no conversion step:

```swift
let model = try X070Backbone.load(fromRwkvq: "~/models/rwkv7-g1d-0.1b-reduction.rwkvq")
var st = RWKVState(cfg: model.cfg)
print(model.prefill([1, 2, 3], state: &st).shape)
```

Both current rwkv-quant presets open this way:

| preset | projections, FFN, head | how they are computed |
|---|---|---|
| `compression` | `sb6`, 4–6 bit, block 32 | decode: a GEMV kernel over the compressed codes, no dense matrix; the FFN value projection through a sparse kernel that skips zero inputs (see below). Parallel pass: dequantised by one Metal kernel per call, then an fp16 matmul. With `useNativeKernel: true`: relayouted once into MLX's quantised container, `quantizedMM` on both paths |
| `reduction` | `sym` (Q6_K-like), 6 and 8 bit, block 16 | decode: a GEMV kernel over the compressed codes, no dense matrix; the 6-bit FFN value projection through a sparse kernel that skips zero inputs (see below). Parallel pass: dequantised by one Metal kernel per call, then an fp16 matmul — MLX's quantised matmul has no block-16 group, and an inexact relayout would be a different base under the same name |

Everything else in the file (norms, token-shift mixes, the low-rank branches)
is unpacked once at load into dense parameters. A target the file keeps dense —
the layer-0 output projection in both presets — stays a frozen dense base.

**The embedding table of `reduction` is not unpacked at all.** It is stored as
`sym` at 8 bits — one byte per element, a scale per block of 16 along the row —
so a row can be read by gathering rows of three buffers. The model keeps the
codes and dequantises the rows it is asked for (`rwkvqEmbTable`, a port of
rwkv-quant's `SymGatherEmb`); the rows are bit-equal to those of the dense
table, which was the largest single item of memory (268 MB at 1.5B against
144 MB of codes). `denseEmbedding: true` builds the dense table instead — a
packed table is not among `weightKeys`, so training the table needs it. The
table of `compression` is `sb6`, whose codes are packed in bit planes with no
row access; it stays dense. So does any table when `paramDType` is not fp16.

**Loading does not spike.** MLX memory during `load(fromRwkvq:)` peaks at the
memory the model keeps: 1.50 GB against 1.48 at 1.5B `reduction`, 2.85 against
2.83 at 2.9B (before: 2.25 against 1.61, and 4.12 against 2.99 — and the
process footprint stayed at the peak). The file is memory-mapped and read in
parts: first everything that unpacks into dense parameters, releasing its
source buffers while the base is not there yet; then the quantised base, each
tensor straight into its final layout, largest first, with r/k/v of a layer
read directly into their shared buffer. The buffers about to be read are
announced to the system (`madvise(WILLNEED)`), so a cold file is read in large
requests ahead of the copy instead of page fault by page fault.

**The numeric norm is fp16**, for dense parameters and for the quantised base
alike: dequantised weights are rounded to fp16 and the projection runs in fp16,
with the input cast in and the result cast back. This is the norm rwkv-quant
measures its presets under; bf16 keeps three fewer mantissa bits in the same
two bytes. Checked against rwkv-metal on 0.1B: KL to an exact evaluation of the
same weights is 4.80e-6 (`reduction`) and 3.72e-6 (`compression`), against
4.68e-6 and 3.71e-6 for rwkv-metal itself. Both types can be overridden
(`paramDType:`, `baseDType:`), and `rwkvqBaseDType` can be switched on a live
model for an A/B in one process. A dense `.safetensors` backbone is unaffected
and stays bf16.

### Speed and memory, against the reference

Measured the way an application would use the model: load a `.rwkvq`, prefill a
512-token prompt, then decode token by token reading the argmax back each step.
M4, 16 GB, fanless; release build; one process per measurement with a pause
between, port and reference interleaved (swap unchanged across every run). The
reference is rwkv-quant's own Metal backend (Python, `mx.compile`) on the same
files and the same text. Separate processes drift by a few percent on this
machine: read the table for the size of the gaps, not for the last digit.

Decode, ms per token:

| | 0.1B | 0.4B | 1.5B | 2.9B |
|---|---|---|---|---|
| `reduction`, this port | 2.95 | 6.54 | 16.6 | 32.9 |
| `reduction`, rwkv-quant | 2.98 | 6.62 | 16.7 | 33.1 |
| `compression`, this port | 2.69 | 5.62 | 13.6 | 25.4 |
| `compression`, rwkv-quant | 2.58 | 5.31 | 12.8 | 24.5 |

Prefill of 512 tokens, ms:

| | 0.1B | 0.4B | 1.5B | 2.9B |
|---|---|---|---|---|
| `reduction`, this port | 76.7 | 220 | 666 | 1350 |
| `reduction`, rwkv-quant | 98.2 | 250 | 708 | 1389 |
| `compression`, this port | 76.0 | 218 | 660 | 1343 |
| `compression`, rwkv-quant | 99.6 | 245 | 712 | 1434 |

A caveat on this row: the reference script calls the model without
`last_only`, so the reference computes the head at all 512 positions and the
port at one. With `last_only=True` the reference takes 659 / 669 ms at 1.5B
and 224 ms at 0.4B `reduction` — level with the port. The reference's prefill
is compiled (`mx.compile`); the port's numbers here are not. With
`useCompiledPrefill` the port takes 630 / 627 ms at 1.5B.

Memory, GB — MLX memory live while decoding / MLX peak during the prefill:

| | 0.1B | 0.4B | 1.5B | 2.9B |
|---|---|---|---|---|
| `reduction`, this port | 0.20 / 0.53 | 0.46 / 0.97 | 1.51 / 2.47 | 2.87 / 4.06 |
| `reduction`, rwkv-quant | 0.20 / 0.93 | 0.46 / 1.49 | 1.50 / 2.82 | 2.86 / 4.36 |
| `compression`, this port | 0.21 / 0.54 | 0.41 / 0.92 | 1.24 / 2.20 | 2.26 / 3.45 |
| `compression`, rwkv-quant | 0.21 / 0.86 | 0.42 / 1.29 | 1.29 / 2.33 | 2.35 / 4.08 |

Loading, memory, GB — MLX peak during the load / MLX memory live after it /
growth of the process footprint:

| | 0.1B | 0.4B | 1.5B | 2.9B |
|---|---|---|---|---|
| `reduction`, this port | 0.20 / 0.20 / 0.21 | 0.45 / 0.45 / 0.47 | 1.50 / 1.48 / 1.52 | 2.85 / 2.83 / 2.88 |
| `reduction`, rwkv-quant | 0.20 / 0.20 / 0.20 | 0.45 / 0.45 / 0.44 | 1.49 / 1.49 / 1.46 | 2.86 / 2.84 / 2.80 |
| `compression`, this port | 0.20 / 0.20 / 0.27 | 0.40 / 0.40 / 0.46 | 1.23 / 1.22 / 1.25 | 2.23 / 2.22 / 2.26 |
| `compression`, rwkv-quant | 0.20 / 0.20 / 0.40 | 0.40 / 0.40 / 0.47 | 1.22 / 1.22 / 1.35 | 2.24 / 2.22 / 2.25 |

Loading, seconds — a cold file / the file in the page cache. Each cold
measurement is taken on a fresh copy of the file written past the page cache,
port and reference in turn:

| | 1.5B `reduction` | 1.5B `compression` | 2.9B `reduction` | 2.9B `compression` |
|---|---|---|---|---|
| this port | 1.2 / 0.52 | 1.04 / 0.47 | 2.40 / 0.81 | 1.85 / 0.83 |
| rwkv-quant | 2.3 / 0.45 | 1.96 / 0.54 | 4.80 / 0.91 | 3.57 / 0.92 |

Where the port stands. **Decode is level with the reference**: within 1% on
`reduction` and 3–6% behind on `compression`. **Prefill is faster** by 3–23%
on the protocol above and level with a reference that is asked for one
position only. **Loading keeps to the memory of the model** and reads a cold
file about twice as fast as the reference; with the file in the page cache the
two are level. Steady-state memory is level, and the prefill peak is lower
throughout. The page cache matters more than it looks: on this machine a
multi-gigabyte file is evicted within minutes, so a cold file is the ordinary
case for an application.

What the prefill path is made of (512 tokens, alternating arms in one process):

- **The frozen WKV runs as one kernel launch over the whole prompt**
  (`wkv7SequenceForward`, a port of rwkv-metal's `wkv7_infer`) instead of
  chunks of 16 with slices, padding and a concatenate. The length is an
  *input* of the kernel, not a constant of its source, so there is one kernel
  per head count and no shader build per prompt length. Bit-equal to the
  chunked pass. 1.5B: 125 → 41 ms for the 24 layers; the prefill 840 → 774 ms,
  0.4B 315 → 251, 0.1B 131 → 94. The trainable kernel still chunks — its
  backward pass rebuilds the state chunk by chunk.
- **The frozen pass is fused where the chains were longest**
  (`frozenPassKernels`, all three on by default). After the first WKV the
  stream is fp32 and every elementwise op of a block is a pass over
  `[B·T, D]` — about 110 such passes a layer. Three pieces are fused, without
  `compile` and so without a trace per prompt length: the tail of tmix (group
  norm, bonus, gate) by the kernel the recurrent step already uses, over B·T
  rows (−39 ms at 1.5B); the layer norms of the fp32 stream by MLX's own
  kernel, as for fp16 and as `nn.LayerNorm` does in rwkv-metal (−20 ms); and
  cmix, where relu and the square stay in fp16 between its two fp16 matmuls
  (−20 ms). The cmix piece is bit-equal — the square of an fp16 number is
  exact in fp32, so there is one rounding either way. The other two move the
  numbers by the noise of the fp16 matmuls (KL 3e-6 to the per-op pass on
  0.1B) and *towards* an exact evaluation: KL 4.80e-6 → 4.36e-6 on
  `reduction`, 6.08e-6 → 5.18e-6 on `compression`. 1.5B: 742 → 668 ms.
  Only layers outside `trainLayers` of a model loaded from `.rwkvq` take this
  path; trained layers, a dense model and the older base path are bit-equal to
  what they were.

Where the time of a 1.5B `reduction` prefill goes now (`decode-bench
--prefill-profile`): 545 ms in the quantised projections of the body (69 ms
dequantising, 476 ms in fp16 matmuls — about 2.6 TFLOPS), 41 ms in WKV, 82 ms
in everything else.

What the decode path is made of, and what each piece bought (alternating arms
on one model unless stated):

- **Quantised projections run through GEMV kernels** ported from rwkv-quant:
  codes are decoded inside the dot product and no dense matrix is
  materialised. One kernel for `sym` (`reduction`: 85.4 → 24.8 ms at 1.5B
  against dequantise-and-matmul) and one for `sb6` (`compression`: 78.9 →
  17.7). Both are bit-equal to rwkv-quant's kernels, and both run in the
  recurrent step only — a kernel is opaque to autograd, so the parallel pass
  and everything a gradient flows through keep dequantise-and-matmul.
  `rwkvqSymDecodeKernel`, `rwkvqSb6DecodeKernel`.
- **`compression` is held as it is in the file** (the K3 interleave) rather
  than relayouted into MLX's quantised container — the default of
  `load(fromRwkvq:)` since 11.10; `useNativeKernel: true` selects the
  container. The two are the same bytes in two layouts, so a base is built for
  one of them. Measured at 1.5B, K3 against the container: load 0.4 s against
  3.7, load peak 1.50 GB against 2.39, live memory 1.22 GB against 1.31,
  prefill 824 ms against 908. Decode KL to an exact evaluation on 0.1B: 2.0e-6
  through the GEMV kernel, 5.3e-6 through the container. What changes with it:
  the parallel pass of `compression` is now dequantise + fp16 matmul, as for
  `reduction` and as in rwkv-quant's backend, so it sits one fp16-matmul noise
  away from rwkv-metal (which uses the container): KL 2.4e-6 on 0.1B, against
  ~1e-8 with `useNativeKernel: true`.
- **The low-rank branches cast their input, not their matrix.** Gate, value,
  iclr and decay are dense fp16 matrices; after the first WKV the stream is
  fp32, and a plain matmul promoted the *matrix* to fp32 on every call — some
  2M elements per layer per token at 1.5B. The step now computes
  `(x as fp16) · Wᵀ` and casts the result back, as rwkv-quant does. This was
  the largest single item: 1.5B `compression` 16.8 → 13.7 ms, `reduction`
  20.9 → 17.0.
- **The step is compiled** (`useCompiledStep`, MLX `compile`): the graph of one
  step is traced once and replayed, with chains of elementwise ops fused
  (0.1B 5.07 → 3.64 ms; 1.5B 24.6 → 22.0 at the time it was added). The
  compiled graph bakes weights and switches in as constants, so it is tied to
  a version counter bumped by every write to weights, adapters, the quantised
  base or a path switch; a stale graph is never run. **Only models with no
  bfloat16 array in the step are compiled** — a model loaded from `.rwkvq`
  with no unmerged adapters, a dense fp32 or fp16 one. MLX (core 0.31.1) names
  the library of a fused kernel by the *kind and size* of its types, and
  float16 and bfloat16 are both "f2": two chains of the same shape, one of each
  type, compiled in one process share a name, and the second runs the first's
  code — garbage, with no error. Keeping bf16 out of compiled graphs removes
  the collision; other models take the per-op path.
- **The WKV step and the tail of tmix are one kernel each** (`useStepKernels`;
  the tail — group norm, bonus and gate — is a port of rwkv-quant's
  `fused_tail`): 0.1B 3.53 → 3.15 ms, 1.5B 18.4 → 17.3. Same numbers up to
  summation order (KL ~1e-6 against the per-op step). Applies to models loaded
  from `.rwkvq`; a dense model keeps the per-op step its decode references
  were taken under.
- **r/k/v of a layer go through one kernel launch** (`rwkvqSymFuseRKV`):
  bit-equal to three launches and free of extra memory. No measurable gain
  here (22.69 → 22.56 ms at 1.5B).
- **The FFN value projection skips zero inputs** (both presets)
  (`sparseValueDecode`, on by default). Its input is relu(key)², and on decode
  85–88 % of it is exactly zero. The kernel skips a block of 32 input channels
  that is all zero and, in the rest, reads the codes of non-zero channels only.
  That needs the codes laid out by input channel rather than by output row, so
  `load(fromRwkvq:)` relayouts the FFN value matrices once while reading the
  file (`sparseValue: true`, the default): the same bytes in another order,
  stored *instead of* the K3 layout — the model does not grow. The parallel
  pass (prefill, training, the long short-pass) dequantises from that layout
  bit-for-bit as from K3, so its numbers and their references do not move; a
  short pass (`shortPassKernelRows`) runs the sparse kernel a row per launch —
  faster than dequantising value for it: a 4-token prefill 36 against 58 ms at
  1.5B, 68 against 107–117 at 2.9B.
  Decode of a whole model (M4 Air, release, arms in alternating processes,
  3 rounds; 7B 2): 1.5B 12.5–12.7 → 10.6 ms/token (−16 %), 2.9B 24.2 →
  19.4–20.0 (−18…−20 %), 7B 50.7–51.2 → 44.7 (−12…−13 %). Memory, load peak
  and prefill (512 tokens: 657 ms at 1.5B, 1320 at 2.9B, logits identical) do
  not change; load takes 0.05–0.09 s longer. KL to the GEMV
  path 2–4e-7 at 1.5B and 2.9B, 1.7e-7 at 7B — ten times below the noise floor
  of the format itself (dequantise + matmul against GEMV: 3–4e-6), top-1 the
  same on 511–512 of 512 tokens. Perplexity by the recurrent step over a mixed
  text (27 chunks of Russian, English, Serbian, code and Chinese, 13.2k tokens):
  1.5B 8.1785 against 8.1784, 2.9B 7.2452 / 7.2452, 7B 6.4677 / 6.4677 — the
  mean NLL difference per token is within ±2e-5 with zero inside every 95 %
  interval of the whole text.
  `reduction` (`sym`, 6-bit FFN) gets the same treatment with its own kernel
  and layout (block 16; the two halves of a 32-channel pair have their own
  scales): dequantisation is bit-for-bit the interleave's in all three output
  types, KL to the sym GEMV 3e-7. One launch of the value projection, 85 %
  zeros: 149 → 39 µs at the 1.5B shape, 223 → 63 at 2.9B, 563 → 150 at 7B;
  whole-model decode 0.4B 6.25–6.30 → 5.74–5.78 ms/token (−8…−9 %), 0.1B
  2.89–2.91 → 2.79–2.83, perplexity 10.5456 / 10.5456 on the same text.
  `sparseValue: false` keeps value in the file's interleave and on the GEMV
  kernel; `useNativeKernel: true` is not affected.
  The short pass threshold of `compression` moved with it: kernels now beat
  dequantise-and-matmul up to T ≈ 13 at 1.5B and 2.9B, 14.5 at 7B, 5–6 at
  0.1B, so it is min(12, D / 160), at least 4 (was D / 256).

**Generation is pipelined** (`GenerationConfig.pipelined`, on by default;
`DecodePipeline` for a hand-written loop) — a port of rwkv-quant's
`generate_step`. With an `eval` per token the GPU idles while the CPU reads the
chosen token, builds the next step and encodes it. The pipeline keeps the token
on the GPU as an array, builds step t+1 from it and queues it with `asyncEval`
*while* the GPU computes token t, then waits only for t. One step is always
computed ahead and is dropped on an early stop; the state left behind already
includes the last token returned.

The token is chosen by `GPUSampler`, entirely on the GPU: greedy, or
temperature with top-k, top-p and repetition / presence / frequency penalties.
It is the same algorithm as the CPU `Sampler`, step for step — checked by
feeding both the *same* uniform number — with one difference in behaviour:
**the random stream is different.** `Sampler` draws from SplitMix64; the GPU
sampler from MLX's keyed generator, split once per token. Each reproduces its
own text from a seed, but for the same seed the pipelined text and the
`pipelined: false` text differ. Greedy generation is bit-identical either way —
tokens, text, stop reason and state, for every stop reason.

Free generation, alternating in one process, ms per token:

| | 0.1B `compression` | 1.5B `compression` | 1.5B `reduction` |
|---|---|---|---|
| greedy, synchronous | 2.78 | 13.91 | 17.54 |
| greedy, pipelined | 2.18 | 12.78 | 16.15 |
| temperature + top-p + penalty, CPU sampler, synchronous | 3.15 | 14.23 | 17.92 |
| temperature + top-p + penalty, GPU sampler, pipelined | 2.50 | 13.07 | 16.48 |

The decode table above is the synchronous greedy path — the same protocol as
the reference's.

How the time of one 1.5B `compression` token divides now (`decode-bench
--step-profile`, `--gemv-micro`): 0.5 ms building the graph on the CPU, 13.3 ms
executing it, of which 9.1 ms is the 144 GEMV launches themselves.

**With `useNativeKernel: true`** the recurrent step feeds `quantizedMM` an fp16
input (head excepted) and the parallel pass an fp32 one; `rwkvqNativeInputDType`
overrides both. What the fp16 input costs, by rwkv-quant's instrument — KL to
the original checkpoint over 12 held-out windows of 256 tokens, paired
bootstrap, parallel pass:

| | KL(original ‖ fp32 in) | KL(original ‖ fp16 in) | change | decode time |
|---|---|---|---|---|
| 0.1B | 0.033165 | 0.033175 | +0.03% [−0.03; +0.11] | −1.4% |
| 0.4B | 0.027963 | 0.027966 | +0.01% [−0.05; +0.07] | −3.1% |
| 1.5B | 0.017904 | 0.017918 | +0.08% [+0.02; +0.14] | −21.9% |
| 2.9B | — | — | — | −23.6% |

**Prefill can be compiled too** (`useCompiledPrefill`), and is off by default:
5–6% faster on top of the fused pass (1.5B: 668 → 630 ms), but every *new*
prompt length costs a trace (60–80 ms; the first
in a process up to 0.8 s) and about 0.1 GB of peak. With a different prompt
length every time that is a net loss; turn it on where lengths repeat.

Open: the rest of the per-op work in the prefill (the six lerps, the casts
around the r/k/v/o matmuls, the low-rank branches — two more fused kernels
would take an estimated 25 ms off 668), and decode of `compression` (3–6%
behind).

The other decode numbers in this section were measured on the older path; see
the note on `baseDType` below.

### Attaching a quantised base to a dense backbone

The usual route is the one above — `load(fromRwkvq:)`, no dense file. The same
`.rwkvq` (or an `export_mlx` **sidecar**, an optional cache that holds the
loader layout ready-made) can also be attached to an already-loaded dense
backbone, which is then told to read from it instead of from its own copies.
Attaching needs only the quantised projections, so it also works with an old,
partial sidecar; building a whole model from a sidecar needs a full export
(see "Not done").

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
// `open` takes a .rwkvq or a sidecar path (without the suffix)
let sidecar = try RwkvqSidecar.open("~/models/0.1B_reduction.rwkvq_mlx")

let info = base.attachRwkvq(sidecar)
print(info.attached,            // tensors now backed by the sidecar
      info.missing,             // wanted but absent — should be empty
      info.freedDenseBytes,     // dense copies dropped
      info.packedBytes)         // what the sidecar holds instead

// Everything downstream is unchanged: decode, reranker, embeddings.
var state = RWKVState(cfg: base.cfg)
let logits = base.prefill([1, 2, 3], state: &state)
print(logits.shape)

base.detachRwkvq()   // only meaningful with dropDenseWeights: false
```

Measured on 0.1B with the `reduction` preset: **73 tensors attached, 270 MB of
dense weights freed, 153 MB packed in their place.**

By default `attachRwkvq` covers the four tmix projections and the two cmix
matrices on every layer plus the LM head. What it covers is configurable, and
so is the type of the base: `baseDType` defaults to `.float16` (the norm
above); `nil` selects the path this port used before — dequantise into the
type of the input, no cast, which after the first WKV means an fp32 matrix and
an fp32 matmul. The measurements in the rest of this section were taken on
that older path.

```swift
let base = try loadBackbone("~/models/world_0.1b_x070.safetensors")
var opts = X070Backbone.RwkvqAttachOptions()
opts.quantizeCmix = true        // also cmix key/value
opts.quantizeEmbedding = true   // see the caveat below
opts.layers = 4 ..< 12          // leave the early layers dense
opts.dropDenseWeights = false   // keep dense copies so detach can restore
opts.useNativeKernel = true     // run through MLX's quantised matmul, see below
print(base.attachRwkvq(try RwkvqSidecar(path: "~/models/q.rwkvq_mlx"),
                       options: opts).attached)
```

`useNativeKernel` is the one option that changes speed rather than what is
quantised. On the norm path (`baseDType: .float16`, the default) the recurrent
step already runs every projection through the GEMV kernels over the packed
codes (as `load(fromRwkvq:)` does), and only the parallel pass — prefill,
training — unpacks a matrix per call into a dense transient. On, the sb6 data is
relayouted once at load into the container MLX's own `quantizedMM` expects, and
no dense matrix is materialised on either pass. The numbers are identical — it
is a relayout, not a requantisation, and the parity is asserted rather than
assumed. On the older path (`baseDType: nil`, which the measurements below
describe) it took decode on 2.9B from 151 to 30 ms/token; against the GEMV
kernels the trade is the one in the `load(fromRwkvq:)` section above. It
defaults to off because the unpack-per-call behaviour is deliberate for QLoRA,
where the frozen base has to stay compressed in memory.

**The embedding table is not quantised by default**, and that is a
considered choice rather than an omission: the sb6 format packs codes in
blocks along the input axis, so a single row cannot be fetched more cheaply
than a block. Reading one token's embedding means unpacking the whole
65536×768 table — about 200 MB of transient per pass. It works, and a test
covers it, but it costs memory to save memory.

### What quantisation does and does not change

It **does** change the numbers, materially. Measured on this 0.1B with the
`reduction` sidecar of the test fixtures (exported in July 2026, an older
preset than today's `files_0110`): relative difference on logits versus the dense model is
**0.62**, and the top-1 token differs on a short prompt. Do not expect
identical output from a quantised and a dense model.

On the older path (`baseDType: nil`; on the norm path today this applies to
the parallel pass only — the recurrent step uses the GEMV kernels) it also
costs about **2.4× on every projection**, and that cost does not go away with
scale. Each projection unpacks the whole matrix and
then does an ordinary matmul; on a `[1, D]` vector both halves are
bandwidth-bound over the same matrix, so unpacking is roughly a second pass.
(`useNativeKernel` removes this entirely — the table below describes the
default.) Measured on the sidecars directly, with swap unmoved either side:

| | dequantise | matmul | together | unpack share |
|---|---|---|---|---|
| 0.1B, `768×768` (×48) | 0.355 ms | 0.334 ms | 0.413 ms | 86% |
| 0.1B, `65536×768` (×2) | 3.919 ms | 2.487 ms | 5.177 ms | 76% |
| 2.9B, `2560×2560` (×128) | 0.624 ms | 0.641 ms | 1.003 ms | 62% |
| 2.9B, `65536×2560` (×2) | 9.423 ms | 7.109 ms | 16.564 ms | 57% |

All of one token's projections under a single `eval` — the four tmix
projections per layer plus the head, which is what `attachRwkvq` covers by
default — come to **8.4 ms on 0.1B and 99.6 ms on 2.9B**. The second number
is a ceiling of about 10 tokens/second before normalisation, WKV, cmix and
sampling are counted at all.

The natural expectation is that unpacking becomes dominant only once matrices
are large. It does not: it is already 76–86% of the work at 0.1B, and its
*share* is slightly lower at 2.9B. The penalty is a roughly constant factor,
not a scale-dependent one.

What the decode-time GEMV kernels (09–11.10) removed is visible in the
traffic. On the older path each projection reads the packed data, writes a
dense float32 copy, and reads it back — for the whole 2.9B model that is 1795 MB + 11 328 MB + 11 328 MB,
about **13.6× the packed size**. A kernel decoding the packed format in place
reads the packed data and nothing else.

`dequantize` takes a `dtype`: the combine is always computed in float, but the
result can be stored as bfloat16 instead of float32, halving the transient. It
is bit-for-bit identical to the float32 result rounded to bfloat16 — which is
what the caller did anyway — and a test asserts that on every tensor of the
sidecar. On a synthetic bfloat16 input the whole token's projections go from
14.2 ms to 7.9 ms on 0.1B and from 139.8 ms to 54.6 ms on 2.9B.

**That saving is not realised today, and the reason matters more than the
saving.** The WKV step computes its recurrence in float32 — it has to — and
returns float32 into the residual stream, from layer 0 onward. So the
activation reaching every projection is float32, the weight is promoted to
match, and asking for bfloat16 changes nothing. `body()` returns float32 on a
dense backbone too.

That promotion is expensive on its own, quite apart from quantisation. With a
float32 activation MLX raises the whole bfloat16 weight matrix to float32
before multiplying. Measured on 0.1B *(debug build)*:

| projection | float32 activation | bfloat16 activation | |
|---|---|---|---|
| tmix `768×768` | 0.302 ms | 0.256 ms | 1.18× |
| head `65536×768` | **5.503 ms** | **1.283 ms** | **4.29×** |

Casting the WKV output back to the compute dtype right after the recurrence is
how the reference implementations do it (state in float32, activations in the
model dtype). It is `X070Backbone.castWKVOutputToComputeDType`, and since
25.10 it is **on by default on a dense base** (including QLoRA and the older
`.rwkvq` path with `baseDType: nil`) and off on the `.rwkvq` norm path (below).
The flag flips on a live object so both branches can be timed in one process;
`wkvOutputCast = nil` returns to the default.

End to end, **release build**, A/B interleaved, two independent runs:

| | off | on | |
|---|---|---|---|
| decode, dense | 15.74 ms/token | **5.58** | **2.82×** |
| decode, quantised | 15.27 | **9.45** | **1.62×** |

The dense figure is 179 tokens/second on a 0.1B. The quantised one is where the
bfloat16 dequantisation path above finally does something: it was blocked by
this leak, not useless.

**The price shows up in the intermediate numbers.** Activations become
bfloat16 — seven mantissa bits — and the agreement between the recurrent and
parallel paths falls from **3.75e-6 to 9.90e-3**, a factor of 2640. Logits move
by 6.9e-3 relative to the current behaviour.

**In perplexity, though, it costs almost nothing.** Measured on 0.1B over
`test.txt` — mixed domains, Russian, Serbian and English, 29 225 tokens in 57
independent 512-token chunks, loss accumulated in float32 for both branches,
both branches in one process:

| | perplexity |
|---|---|
| off (float32 activations) | 16.8459 |
| off again, as a control | 16.8459 |
| on (bfloat16 activations) | **16.8610** |
| | **+0.090%** |

For scale: rwkv-quant's `reduction` preset costs +0.12% and is described there
as "degradation near zero, suitable as a QLoRA base". So the trade is **2.82×
decode for 0.090% perplexity**, and the cost is smaller than what this family
of projects already treats as negligible.

On a deeper model the cost is smaller, not larger: 1.5B (24 layers) +0.018%
(measured in rwkv-metal). **The default, since 25.10:**

- **dense base — on.** That is how the official implementation and mlx-lm
  compute, and the price above is below what this family of projects treats
  as negligible.
- **`.rwkvq` norm path (fp16 base, `load(fromRwkvq:)`) — off.** There the
  residual stream is float32 by design, as in rwkv-quant, the decode step runs
  a fused tail kernel that the cast bypasses, and the cast measurably moves the
  numbers away from exact computation (KL on 0.1B 3.7–4.8e-6 → 1.0e-5).
- **an explicit choice wins** (`castWKVOutputToComputeDType = true / false`).

The Python reference (rwkv-metal, `CAST_WKV_OUTPUT = False`) and every parity
fixture taken from it are without the cast, so the parity tests — and the
tests of exact identities between paths (recurrent against parallel, chunked
against whole, GradCache against the plain pass), which hold to ~1e-6 only in
float32 activations — set the flag off explicitly; under the cast those paths
agree to ~1e-2, which the tests of the flag itself bound.

### The decay `w` is computed in float32

The WKV decay is `w = exp(−e^−½ · σ(raw))` with `raw = w0 + B(tanh(A(xw)))`. It
lies in `[0.545, 1]`, where a bfloat16 step is 2⁻⁹ and a float16 step 2⁻¹¹, so
rounding `w` to the model dtype turns the slow channels (`1 − w` below ~1e-3)
into exactly 1.0 — they stop forgetting. In bfloat16 that is about 40 % of the
values. The official kernel, rwkv_lightning and rwkv-metal 0.5.0
(`W_IN_KERNEL`) compute `w` from the raw value in float32, and so does this
package by default since 12.12 (not yet tagged):

```swift
func chooseDecay(_ bb: X070Backbone) {
    bb.wkvDecay = .inKernel   // default: float32; on the trainable path the raw
                              // value goes into the WKV kernel, which computes w
                              // and dw/draw itself
    bb.wkvDecay = .fp32       // the same numbers, w computed by MLX operations
    bb.wkvDecay = .rounded    // before 12.12: w rounded to the model dtype
}
```

`.inKernel` and `.fp32` give bit-identical forward passes on every path; the
gradient with respect to the raw value differs by the order of the chain-rule
multiplications (~1e-7 relative). `.inKernel` only changes the trainable path:
there it saves the float32 σ and exp tensors autograd would otherwise keep
(LoRA step on 0.1B, T = 512, all layers: 1.57 GB peak against 1.59 GB). Decode
and prefill speed are the same in all three modes (0.1B bfloat16, 1.5B
`.rwkvq`, release, arms in separate processes). The flag is live: switching it
rebuilds the compiled decode step. `RWKVBlock` (the reranker head) has the same
property.

On a float32 model the three modes are identical. On a bfloat16 model the
logits of 0.1B move by ~2e-3 relative; an adapter or a state trained with the
rounded decay is ~0.002 nats worse under float32 decay and vice versa
(rwkv-metal, World 0.1B, three seeds), so load such files with `.rounded`.

Training an embedder under the cast does not measurably change quality
(25.10): g1d 0.1B dense bf16, top 4 layers, retrieval, 200 steps, 300 held-out
queries, three seeds, `embed-run --wkv-cast on|off` — MRR 0.756 with the cast
against 0.759 without, −0.003 [−0.009; +0.001] (paired bootstrap over queries,
`python -m rwkv_metal.stats.paired`). The other embedding and reranker quality
numbers in their guides were measured with the cast off and not re-measured.

It does **not** change which pass you are in. Recurrent decode on a quantised
backbone matches the parallel pass on the *same* quantised backbone to
**8.0e-7** — the same order as dense (7.4e-7). That comparison is the right
one: comparing quantised decode against the *dense* model would measure the
quality of the quantisation, not the fidelity of the decoder.

Quality is a property of the preset and the calibration, measured in
rwkv-quant on its 1.5B reference: `reduction` at 2.35× size costs +0.12%
perplexity, `compression` at 3.04× costs +2.47%. Those numbers come from that
project's benchmarks, not from measurements here.

### The sidecar carries its own names

`.rwkvq` uses the "world" naming convention; the x070 backbone uses its own.
`RwkvqNaming.worldKey(forX070:)` is the mapping, and without it `attachRwkvq`
would find nothing and quietly report zero tensors attached. `info.missing`
exists to make that visible — an empty `missing` is the thing to check after
attaching.

---

## Measured numbers

| | value | measured on |
|---|---|---|
| recurrent vs parallel, dense | 7.4e-7 relative, same top-1 | single prompt |
| recurrent vs parallel, quantised | 8.0e-7 relative, same top-1 | single prompt |
| decode with LoRA vs parallel | 1.1e-5 relative | single prompt |
| quantised vs dense, logits | 0.62 relative, different top-1 | single prompt |
| `.rwkvq` attach, 0.1B `reduction` | 73 tensors, 270 MB freed, 153 MB packed | — |
| reranker prefix / tail | 72.0 ± 0.2 ms / 6.1 ± 0.0 ms | 200 prefixes, 3 runs (July) |
| reranker encoding, Swift vs Python (rwkv-metal) | 8.77 s vs 9.40 s; prefix 37.6 / 40.1 ms, tail 7.17 / 7.04 ms | `Scripts/bench_compare.sh`, release, 200 prefixes of ≤ 600 characters, 3 runs interleaved, no swap (25.10) |
| reranker direct vs indexed | 6.5e-4 absolute, same ordering on 640 pairs | single run |
| embedding, raw base cos+ / cos− | 0.8619 / 0.8723 | 40 rows, single run |
| **decode, greedy, release build** | **5.58 ms/token (179 tok/s)** | 48 tokens, WKV output cast on |
| perplexity, WKV cast off / on | 16.8459 / 16.8610 (+0.090%) | test.txt, 29 225 tokens, 57 chunks |
| decode, greedy, release, cast off | 15.74 ms/token | same run, A/B interleaved |
| prefill, 1024 tokens, parallel vs recurrent | 321 ms vs 30262 ms (94×) | single run, debug build |
| decode, greedy | 34.30 ms/token | 64 tokens, debug build |
| decode, `T = 1` + `topP = 0.9` | 34.93 ms/token | 64 tokens, debug build |
| one `pick`, vocab 65536 | 1.54 ms | 500 draws, debug build |
| CTRL penalty on an all-negative, fully-covered distribution | 164 repeats vs 128 unpenalised | 5 tokens, 300 steps |

**Read memory as physical footprint, not RSS.** Metal buffers live in
IOAccelerator and only partly show up in `ps -o rss`: on one run whose
footprint reached 11.6 GB, RSS reported 0.4 GB. Use `vmmap --summary <pid>`.

**Any measurement taken while the machine swaps is invalid, not merely
degraded.** Count swap pages before and after and discard the run if they
moved.

---

## Not done

- **Batched decode is not pipelined.** `generateBatch` reads the chosen ids
  back to the CPU every step and samples on the CPU; the GPU sampler and the
  pipelined loop of `generate` are single-row.
- **No beam search or the more exotic selection schemes** (typical sampling,
  mirostat). Temperature, top-k, top-p and the penalties are there; each
  further scheme adds a branch to one loop, and is worth adding against a
  request rather than in advance.
- **`weight(_:)` on a quantised backbone dequantises.** It reads through the
  sidecar or, when only the native container is left, through MLX's own
  `dequantized`. That is a one-off cost and the right tool for copying weights
  out; on the hot path go through the projection instead.
- **An old sidecar is not self-contained.** `X070Backbone.load(fromRwkvq:)`
  builds a model from the `.rwkvq` alone (above), and a sidecar from a *full*
  `export_mlx` export — every tensor, not only the quantised projections —
  works the same through `load(fromSidecar:)`. A sidecar exported before the
  full export landed (August 2026) holds only the sb6 projections: it can only
  be attached to an already-loaded dense backbone (`attachRwkvq`).
  `load(fromSidecar:)` (and `load(fromRwkvq:)` given a sidecar path) refuses it
  with `RwkvqError.partialExport`, whose message says what is missing and what
  to do instead: re-export with a full `export_mlx`, or load the `.rwkvq`
  directly.
- **Prefill is single-sequence.** It runs the parallel pass, but for one
  prompt at a time; several prompts mean several passes rather than one padded
  batch. `bodyWithState` already accepts a mask and per-row end indices, so
  the pieces are there — what is missing is the batched decode to continue
  with.
