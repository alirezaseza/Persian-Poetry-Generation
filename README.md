<div align="center">

# 📜 Persian Poetry Generation

**A Persian poetry language model built from scratch in PyTorch.**
Custom data pipeline · Llama-style Transformer · rhyme-weighted training · constrained, self-verifying decoding · Telegram bot

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/kernels-Triton%20(optional)-76B900)](https://github.com/triton-lang/triton)
[![Telegram](https://img.shields.io/badge/bot-Telegram-2CA5E0?logo=telegram&logoColor=white)](https://core.telegram.org/bots)
[![Stars](https://img.shields.io/github/stars/alirezaseza/Persian-Poetry-Generation?style=flat)](https://github.com/alirezaseza/Persian-Poetry-Generation/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/alirezaseza/Persian-Poetry-Generation)](https://github.com/alirezaseza/Persian-Poetry-Generation/commits/main)

[About](#-about) · [Architecture](#-system-architecture) · [Data](#-data-pipeline) · [Model](#-model-architecture) · [Training](#-training-system) · [Decoding](#-constrained-decoding) · [Results](#-results) · [Quick start](#-quick-start) · [CLI](#-cli-reference) · [Bot](#-telegram-bot) · [Reliability](#-reliability) · [Limits](#-design-trade-offs-and-limitations) · [فارسی](#-فارسی)

</div>

---

## 📖 About

Classical Persian poetry is rigidly structured: **qafiye** (rhyme), **radif** (refrain), paired hemistichs (**mesra**) and a controlled rhythm. A generic language model learns these only statistically and breaks them often. Counting syllables or guaranteeing a rhyme is not something next-token prediction does on its own.

This project solves the problem in **three cooperating layers**:

1. **Representation:** poems are encoded with control tokens (poet, form, rhyme, refrain, syllable count), so structure can be *requested* at inference time.
2. **Model:** a compact decoder-only Transformer trained from scratch (prose pretraining, then poetry finetuning) with a loss that up-weights rhyme positions.
3. **Decoding:** couplet-level sampling with hard verification (rhyme, refrain, rhythm, vocabulary, repetition), retries and backtracking, plus optional style reranking.

> **No pretrained weights are used.** Tokenizer, architecture, training and decoding all live in this repository.

## ✨ Highlights

- **Llama-style stack at small scale:** RMSNorm, RoPE, grouped-query attention, QK-Norm, SwiGLU, tied embeddings, KV cache. Five sizes, 38M to 202M parameters.
- **Structure as input:** control tokens for poet, form, qafiye, radif and syllable count (17 syllable tokens, 6 to 22).
- **Rhyme-aware loss:** extra weight on the last tokens of every hemistich and on the couplet terminator.
- **Verified generation:** every couplet is checked against rhyme, refrain, rhythm, lexicon and repetition rules before it is accepted; failures trigger temperature escalation and backtracking.
- **Self-sizing training:** `--size auto` benchmarks *your* GPU and picks the largest model that still gets at least 12 training tokens per parameter in the time budget.
- **Robust runs:** atomic checkpoints, resume by re-running the same command, EMA, NaN/OOM guards, safe stop via `Ctrl+C` or a `STOP` file.
- **Optional Triton kernels** (RMSNorm, SwiGLU, cross-entropy) that are self-tested against PyTorch at startup and fall back automatically.
- **Production bot:** queue, live progress, cancel, timeout, credits with automatic refund, admin tools.

## 🏗 System architecture

~~~mermaid
flowchart TB
    subgraph DATA[Data pipeline]
        G[Ganjoor poetry] --> CL[Clean, dedupe, rhyme and rhythm filters]
        P[Wikisource, Wikipedia, naab] --> PC[Prose cleaning]
        CL --> TK[BPE tokenizer 16K + control tokens]
        PC --> TK
        TK --> BIN[uint16 token files, start offsets, sampling weights]
    end
    subgraph TRAIN[Training]
        BIN --> PRE[Pretrain: 85 percent prose]
        PRE --> FIN[Finetune: 85 percent poetry]
        FIN --> STY[Style stage, optional]
        PRE --> CK[Checkpoints + best.pt]
        FIN --> CK
    end
    subgraph SERVE[Generation and serving]
        CK --> GEN[Couplet-level sample, verify, backtrack]
        GEN --> RR[Style rerank, optional]
        BOT[bot.py] --> CORE[core.py] --> ADP[generate_fast.py] --> CLI[poet.py gen]
        CLI --> GEN
    end
~~~

| Layer       | Files                                          | Responsibility                                                      |
| ----------- | ---------------------------------------------- | ------------------------------------------------------------------- |
| Pipeline    | `poet.py` (1.6k lines)                         | Data prep, model, loader, training loop, generator, CLI, selftest   |
| Text        | `poet_text.py`                                 | Normalization, rhyme detection, syllable heuristic, prose cleaning  |
| Kernels     | `ops.py`                                       | Triton RMSNorm / SwiGLU / cross-entropy with PyTorch references     |
| Style       | `stylekit.py`, `stylecheck.py`                 | Heuristic register features, distance to a real poet                |
| Bot         | `bot.py`, `core.py`, `texts.py`, `textutil.py` | Telegram UI, credits, job control, messages, input validation       |
| Integration | `generate_fast.py`                             | Maps the bot's flags onto `poet.py gen`                             |

## 🔤 Text representation

A poem is one flat token stream with control tokens:

~~~text
<|poem|> poet <|sep|> form <|rhy|> qafiye [<|rad|> radif] <|s12|> <|n|>
hemistich_a <|m|> hemistich_b <|n|>
hemistich_a <|m|> hemistich_b <|n|>
...
<|end|>
~~~

- The **header** carries poet, form, qafiye, radif and one syllable token (the poem's median hemistich length). At inference the same header conditions generation.
- `<|m|>` separates hemistichs, `<|n|>` ends a couplet (and the header), `<|end|>` ends the poem, `<|prose|>` marks prose windows.
- **Tokenizer:** BPE, 16,000 vocabulary, `Metaspace` pre-tokenizer, alphabet restricted to Persian letters plus ZWNJ. 27 special tokens (10 structural + 17 syllable tokens).
- **Poet masking:** 15% of training poems use an *unknown poet* tag, so the model also works without a poet. Poets with fewer than 20 poems and forms with fewer than 30 map to the unknown tag.
- Text is normalized first: Arabic to Persian letters, diacritics removed, Latin letters and digits rejected, ZWNJ normalized.

## 🗄 Data pipeline

**Poetry (Ganjoor)** goes through four filters (`prepare_poems`):

1. **Deduplication:** couplets are hashed (spaces and ZWNJ ignored); a poem is dropped if at least 60% of its couplets were already seen.
2. **Typo filter:** couplets that contain a word occurring only once in the corpus are dropped.
3. **Rhythm filter:** hemistich syllable counts must stay within 3 of the poem's median. The filter is skipped when fewer than 75% of hemistichs fall within ±2 (the estimate is then considered too noisy).
4. **Rhyme filter:** `detect_rhyme` finds the radif (up to 3 words) and qafiye (suffix up to 3 letters). Couplets that break the rhyme are removed; ghazals and qasidas without detectable rhyme are dropped.

**Split and sampling**

- The validation split is **by poem** (1 in 50, hashed), so no poem leaks across the split.
- A word **lexicon** is built from training poems and later restricts generation.
- Per-poet sampling weights (Hafez 6, Saadi 5, ...) are **capped at `--wcap` = 2.0** so a few poets do not dominate.
- Tokens are stored as `uint16` and read via `np.memmap`; two background threads feed a queue of pinned-memory batches.

**Prose** comes from Wikisource, Wikipedia (60% of the character budget) and naab. A paragraph is kept only if at least `--classic-min` (0.85) of its words are known from the poems, which keeps prose close to the poetic vocabulary. Budget: `max(450M, hours x 75M)` characters.

**Syllable heuristic.** Persian spelling omits short vowels, so exact *arud* meter cannot be read from text. `syl_count` is an estimate (±1 to 2 per hemistich). It is used only as a proxy: to remove broken lines, to build the header token, and to check rhythm while generating.

## 🧠 Model architecture

Decoder-only, pre-norm, Llama-style (`PoetGPT`):

~~~mermaid
flowchart LR
    T[Token + tied embedding] --> B
    subgraph B[Decoder block x N]
        direction TB
        R1[RMSNorm] --> A[GQA attention<br/>QK-Norm + RoPE] --> R2[RMSNorm] --> F[SwiGLU]
    end
    B --> N[RMSNorm] --> H[Tied output head]
~~~

~~~text
h = x + Attention(RMSNorm(x))
y = h + Dropout(SwiGLU(RMSNorm(h)))
~~~

| Size  | dim  | Layers | Heads / KV | FFN hidden | Parameters | Embedding share |
| ----- | ---- | ------ | ---------- | ---------- | ---------- | --------------- |
| small | 512  | 10     | 8 / 4      | 1408       | 37.7M      | 21.7%           |
| base  | 640  | 12     | 10 / 5     | 1728       | 64.8M      | 15.8%           |
| large | 768  | 12     | 12 / 6     | 2048       | 90.2M      | 13.6%           |
| xl    | 896  | 14     | 14 / 7     | 2432       | 139.6M     | 10.3%           |
| xxl   | 1024 | 16     | 16 / 8     | 2752       | 202.0M     | 8.1%            |

Context length 512, `head_dim` 64 for every size, vocabulary rounded up to a multiple of 64.

**Design notes**

- **QK-Norm:** a learned `RMSNorm(head_dim)` on queries and keys before RoPE bounds attention logits and keeps small-model training stable.
- **RoPE** (theta 10,000, half-split layout) is computed in fp32 and cast back.
- **GQA:** 2 query heads per KV head. K and V are expanded with `repeat_interleave` only for the attention call, and the **cache stores the un-repeated K/V**, so cache memory scales with KV heads.
- **Fused SwiGLU projection:** gate and up share one matrix.
- **Tied embeddings** matter most for small sizes (about a fifth of `small` is the embedding matrix).
- **Initialization:** normal(0, 0.02); output projections are scaled by `1/sqrt(2 x layers)` to control residual-stream variance with depth.

**KV-cache memory** (16-bit, per sequence; `2 x layers x kv_heads x 64 x 2 bytes` per token):

| Size  | Per token | 512 tokens | Same model with full multi-head |
| ----- | --------- | ---------- | ------------------------------- |
| small | 10 KiB    | 5 MiB      | 10 MiB                          |
| base  | 15 KiB    | 7.5 MiB    | 15 MiB                          |
| large | 18 KiB    | 9 MiB      | 18 MiB                          |
| xl    | 24.5 KiB  | 12.25 MiB  | 24.5 MiB                        |
| xxl   | 32 KiB    | 16 MiB     | 32 MiB                          |

**Cache correctness is tested:** `python poet.py selftest` asserts that incremental decoding with the cache (including multi-token chunks) equals the full forward pass within 1e-3.

## 🔬 Computational architecture and training invariants

The implementation is a decoder-only autoregressive language model with a deliberately separated **offline training path** and **online constrained-generation path**. The neural network learns token distributions; the surrounding system owns corpus structure, hard validity constraints, checkpoint recovery and delivery. This division is important: the model is not asked to learn every rule of Persian poetic form as a soft statistical preference.

### Forward-pass data path

```mermaid
flowchart LR
    IDS["Token IDs · B × T"] --> EMB["Tied token embedding"]
    EMB --> BLOCKS["Decoder blocks × depth"]
    subgraph BLOCKS["Pre-norm decoder block"]
        RMS1["RMSNorm"] --> QKV["Fused QKV projections"]
        QKV --> QKN["QK normalization"]
        QKN --> ROPE["Rotary position embedding"]
        ROPE --> GQA["Causal grouped-query attention"]
        GQA --> RES1["Residual add"]
        RES1 --> RMS2["RMSNorm"]
        RMS2 --> SWIGLU["Fused gate/up · SwiGLU"]
        SWIGLU --> RES2["Residual add"]
    end
    BLOCKS --> FINAL["Final RMSNorm"]
    FINAL --> HEAD["Tied vocabulary projection"]
    HEAD --> LOGITS["Next-token logits · B × T × V"]
```

The attention implementation separates query-head count from key/value-head count. Queries are projected at the full attention-head width; keys and values are stored at the smaller KV-head width and expanded for the attention operation. During incremental generation, the cache stores the unexpanded K/V tensors. This is the memory-saving property of grouped-query attention: cache growth is proportional to the number of KV heads, not the number of query heads.

RoPE is applied to position-aware queries and keys, while QK-Norm stabilizes their per-head scale before attention. SwiGLU uses a fused gate/up projection path. Input and output token embeddings are tied, reducing parameter count, especially in the smaller configurations.

### Training data plane

The corpus is transformed into contiguous token arrays plus poem-start offsets and sampling metadata. Training batches are sampled as fixed-length windows rather than loading complete poem objects into GPU memory. Token storage uses uint16, and memory-mapped arrays allow the loader to address large datasets without copying the complete token stream into RAM.

The loader combines poem and prose windows according to the active curriculum stage. Per-poet sampling weights are capped to reduce domination by high-volume poets. The validation split is deterministic at the poem level, so windows from one poem do not leak across train and validation sets.

The model sees structural metadata as tokens in the sequence. Poet, form, rhyme, refrain and syllable target are therefore part of the conditioning context, not a separate classifier head. This keeps the generation interface autoregressive while making the requested poetic form explicit to the model.

### Optimization and checkpoint state

A training run is a resumable state machine, not just a saved weight tensor. Its checkpoint state includes the model, optimizer, EMA state, step counters, elapsed-time budget, best validation score and early-stopping state. Checkpoints are written atomically through a temporary file and rename; the loader can fall back to a previous valid checkpoint if the newest one is damaged.

The time-based schedule uses elapsed training time rather than assuming a fixed number of steps per hour. This makes the run terminate against its configured wall-clock budget on GPUs with different throughput. It does not make two runs bit-for-bit equivalent: kernel selection, hardware throughput, data-loader timing and random sampling still affect the trajectory.

EMA weights are maintained alongside raw model weights. At evaluation time both are compared on the relevant validation objective, and the selected checkpoint records which parameter set produced the best result. The validation metric is unweighted token negative log-likelihood; the rhyme-aware weighting is a training objective and is not mixed into the reported perplexity.

### Generation as constrained search

The decoding system treats each couplet as a small constrained-search problem:

1. Prefill the shared prompt once and replicate the resulting KV cache across candidate rows.
2. Sample candidate continuations in parallel under token-level structural restrictions.
3. Decode complete hemistich pairs and run deterministic validators on the decoded text.
4. Discard invalid candidates before ranking; rank survivors by model log-probability.
5. If no candidate survives, adjust sampling pressure and retry. After repeated failures, backtrack by removing the last accepted couplet rather than keeping a structurally invalid poem.

This is a **generate → validate → select → recover** architecture. The neural model supplies linguistic plausibility; validators enforce explicit structural invariants. It costs additional inference compute, but it makes the validity policy inspectable and testable instead of relying on the model to obey a prompt perfectly.

The validators are intentionally described as computational constraints, not as a complete formalization of Persian prosody. The syllable counter is heuristic, and the system does not claim exact aruz scansion.

### Serving boundary and resource isolation

The Telegram bot does not keep a shared model instance resident between user jobs. It queues requests, debits credits, launches the generation adapter as a subprocess, streams progress from its output, and terminates the child process on cancellation or timeout. This creates a strong process boundary for GPU memory and cancellation, at the cost of loading model weights for each generation job.

The bot's core module owns credit accounting, request validation, command construction and output parsing. The adapter translates bot-level options into the CLI contract. The generator remains usable independently from Telegram, so model development and inference testing do not depend on the bot runtime.

## 🎯 Training objective

Next-token cross-entropy with extra weight on structure-bearing tokens:

~~~text
w_t = 1 + rhyme_w * 1[ target_t is <|n|> or one of the 5 tokens right before a <|n|> target ]
L   = ( sum_t  w_t * nll_t ) / N          (rhyme_w = 1.0, so weights are 1 or 2)
~~~

- The five tokens before each `<|n|>` are the end of the hemistich, where **qafiye and radif** live. The terminator itself (the decision to end the couplet) is weighted too.
- The header's qafiye, radif and syllable tokens also receive weight 2, because they precede the header's `<|n|>`.
- Logged and validation numbers use the **unweighted** mean NLL, so perplexity stays comparable.

## 🏋 Training system

### Curriculum

| Stage    | Prose share | Dropout | Peak LR | Warm-up | Eval every | Early stop | Starts from        |
| -------- | ----------- | ------- | ------- | ------- | ---------- | ---------- | ------------------ |
| pretrain | 85%         | 0.05    | 6e-4    | 300     | 500 steps  | none       | scratch            |
| finetune | 15%         | 0.15    | 1.5e-4  | 100     | 250 steps  | patience 5 | `pretrain/best.pt` |
| style    | 15%         | 0.15    | 1.5e-4  | 100     | 250 steps  | patience 5 | `finetune/best.pt` |

`--hours` (default 16) is split by `--pre-frac` (default 0.65). Without prose data pretraining is skipped.

### Optimization

- **Time-based LR schedule:** linear warm-up, then cosine decay to 10% of peak, where progress is elapsed time over the time budget. A run always ends exactly on its budget.
- **AdamW (fused):** betas (0.9, 0.95), weight decay 0.1 on matrices and 0 on norms, gradient clipping at 1.0.
- **Batch:** 49,152 tokens per step by default, built with gradient accumulation over an auto-tuned micro-batch.
- **Mixed precision:** bf16 when supported, otherwise fp16 with `GradScaler`; TF32 enabled.
- **EMA** (decay 0.999) with warm-up `min(0.999, (1+step)/(10+step))`.

### Evaluation and model selection

Every evaluation scores **both raw and EMA weights** on the validation windows (192 poem windows, 96 prose windows). The better one is saved as `best.pt` when it improves (the file records whether it came from EMA or raw weights). Pretraining is judged on prose loss, finetuning on poem loss. During finetuning each evaluation also writes a sample poem to `samples.txt`, so quality can be inspected over time.

### Auto sizing and batch tuning

- `--size auto` builds each candidate, skips those that do not fit memory (about 20 bytes per parameter for fp32 weights, gradients, AdamW states and EMA), tunes the micro-batch, **measures real tokens per second**, and keeps the largest size that still gets at least `--min-ratio` (12) tokens per parameter while seeing the data at most about 6 epochs. The result is cached in `size.txt`.
- The micro-batch search tries 16, 12, 8, 6, 4, 3, 2, 1 and keeps the first whose peak memory fits what is actually free.

### Triton kernels

`ops.py` fuses **RMSNorm**, **SwiGLU** and **cross-entropy** (forward and backward). These operations are memory-bound, so fusing removes intermediate tensors and extra passes. The cross-entropy kernel works from log-sum-exp over 4096-wide vocabulary blocks. Kernels are enabled **only after a startup self-test** compares each one (forward and backward) with its PyTorch reference; otherwise training uses plain PyTorch and prints the reason.

## 🧩 Constrained decoding

The model cannot count syllables or guarantee a rhyme, so generation (`Gen.poem`) adds guarantees at three levels:

~~~mermaid
flowchart TB
    H[Header: given by user or sampled by the model] --> PRE[Prefill once, copy KV cache to K rows]
    PRE --> TS[Token level: banned tokens, one m then n, hemistich 3 to 36 tokens]
    TS --> CV[Couplet level: valid and repeat checks]
    CV --> OK{Any survivor?}
    OK -- yes --> PICK[Rank by mean log-prob, pick among top 3, append]
    OK -- no --> RETRY[Raise temperature, relax syllable tolerance, resample]
    RETRY --> BT{6 failed rounds?}
    BT -- yes --> BACK[Backtrack: drop last accepted couplet]
    BT -- no --> TS
    PICK --> NEXT[Next couplet]
    NEXT --> TS
    PICK --> DONE[Poem complete]
    DONE --> OUT[Best-of poems ranked by score, optional style rerank]
~~~

**1. Header.** If you give no rhyme and the form is a ghazal or qasida, the model **chooses the qafiye, radif and syllable count itself** (up to 10 tries). With `--first`, the qafiye is inferred from the last two letters of the given hemistich's last word.

**2. Token level.** K couplets (`--cands`, default 8) are sampled **in parallel**. The prompt is prefilled once and its KV cache is expanded to K rows, so the shared prefix is computed a single time. Structural and syllable tokens are banned, each couplet must contain exactly one `<|m|>` then `<|n|>`, a hemistich needs at least 3 tokens and is forced to end at 36. If the prompt plus 64 steps exceeds the context, a slower full-forward path is used.

**3. Couplet level.** Each candidate must pass every check:

| Check                | Rule                                                                                                  |
| -------------------- | ----------------------------------------------------------------------------------------------------- |
| Size                 | 2 to 15 words per hemistich; character-length ratio between 0.5 and 2                                 |
| Lexicon              | every word must be in the poetry lexicon (count at least `--min-word-count`, default 3)               |
| Rhythm               | estimated syllables within `--tol` of the target (+1 after 3 failed rounds)                           |
| Rhyme                | second hemistich ends with the radif, and the word before it with the qafiye                          |
| Matla                | first couplet of a ghazal or qasida must rhyme in **both** hemistichs                                 |
| Unique rhyme word    | each qafiye word may appear once per poem                                                             |
| Masnavi (`--pair`)   | hemistichs share their last 2 letters but are different, unused words                                 |
| Repetition           | no repeated content word in a hemistich; at most 80% word overlap between hemistichs; no earlier line with the same first 3 words, a shared 3-word sequence, or at least 75% word overlap |

**4. Selection and recovery.** Survivors are ranked by **mean token log-probability** and one of the **top 3** is chosen at random. Each failed round raises the temperature by 0.03 (up to +0.24). After 6 failed rounds the last accepted couplet is dropped (backtracking); after 12 such failures the poem is abandoned. A poem needs at least 3 couplets (maximum 8) and respects `--max-seconds` (default 90).

**5. Poem level.** `--best-of` complete poems are generated and sorted by average score; the top `--n` are returned. With `--style-weight w`, poems are re-sorted by `score - w x distance`, where the distance is the mean absolute z-score (clipped at 4) of six heuristic features against up to 600 real poems of that poet and form: archaic function words, word rarity, rare-word share, type-token ratio, hemistich length and rhyme diversity. These are register heuristics, not a literary measure.

| Goal                       | Change                                           |
| -------------------------- | ------------------------------------------------ |
| More varied poems          | raise `--temp` or `--top-p`                      |
| More reliable structure    | raise `--cands` or `--best-of`, lower `--temp`   |
| Strict meter               | set `--syl`, lower `--tol`                       |
| Closer to a poet           | `--style-weight 0.3`                             |
| Faster                     | lower `--best-of`, `--cands`, `--couplets`       |
| Free vocabulary            | `--no-lexicon` (more creative, more errors)      |

## 📈 Results

![Training curves](training_curves.png)

Validation perplexity on poems (EMA weights) falls from about **30.5** at the first plotted point to about **26** after finetuning.

> These numbers measure language modeling, not literary quality. Judge output by reading it and with `stylecheck.py`.

## 🚀 Quick start

**Requirements:** Python 3.10+ and an NVIDIA GPU with CUDA for training. Install the [PyTorch build](https://pytorch.org/get-started/locally/) for your system first.

~~~bash
git clone https://github.com/alirezaseza/Persian-Poetry-Generation.git
cd Persian-Poetry-Generation
pip install -r requirements.txt

python -u poet.py selftest              # ~30 s: text utils, KV-cache equivalence, loss/backward
python -u poet.py all --smoke           # tiny end-to-end run in poet3_smoke/
python -u poet.py all --hours 16        # data + pretrain + finetune (re-run the same command to resume)
~~~

> Data preparation needs `ganjoor-data.tar.zst` next to `poet.py`. It is **not** part of this repository, and neither are the trained weights.

**Generate**

~~~bash
python poet.py gen --poet حافظ --form غزلیات
python poet.py gen --qafiye ان --radif ما
python poet.py gen --poet سعدی --n 3 --best-of 8 --style-weight 0.3
python poet.py gen --form مثنویات --pair
~~~

**Stop safely:** press `Ctrl+C` once or create a file named `STOP`. Run the same command again to resume.

**Outputs** (under `poet3/`, or `$POET_DIR`): `data/` (tokenizer, token files, lexicon, metadata), `pretrain/`, `finetune/`, `style/` (each with `best.pt` and recent `ck_*.pt`), `samples.txt`, `final_poems.txt`, `size.txt`.

## ⚙️ CLI reference

Subcommands: `data` · `train` · `gen` · `all` · `selftest`.

**Training and data**

| Flag                | Default       | Meaning                                                       |
| ------------------- | ------------- | ------------------------------------------------------------- |
| `--hours`           | 16            | Total training time (pretrain + finetune)                     |
| `--pre-frac`        | 0.65          | Share of hours for prose pretraining                          |
| `--stage`           | both          | Train only `pretrain`, `finetune` or `style`                  |
| `--size`            | auto          | `auto`, `small`, `base`, `large`, `xl`, `xxl`                 |
| `--min-ratio`       | 12            | Auto size: minimum training tokens per parameter              |
| `--batch-tokens`    | 49152         | Tokens per optimizer step                                     |
| `--lr`              | stage default | Peak learning rate                                            |
| `--eval-every`      | stage default | Steps between evaluations (500 pretrain, 250 otherwise)       |
| `--patience`        | 5             | Finetune: stop after N evaluations without a new best         |
| `--wcap`            | 2.0           | Cap on per-poet sampling weight                               |
| `--prose-mix`       | stage default | Share of prose windows in finetune/style                      |
| `--prose-chars`     | auto          | Maximum characters taken from Wikisource                      |
| `--classic-min`     | 0.85          | Required share of known words in prose paragraphs             |
| `--no-prose`        | off           | Train on Ganjoor only                                         |
| `--rebuild`         | off           | Rebuild the dataset                                           |
| `--smoke`           | off           | Tiny end-to-end test (0.2 h)                                  |

**Generation**

| Flag                  | Default   | Meaning                                                        |
| --------------------- | --------- | -------------------------------------------------------------- |
| `--poet`, `--form`    | -, غزلیات | Poet and form tags                                             |
| `--qafiye`, `--radif` | model     | Force rhyme and refrain (otherwise sampled for ghazal/qasida)  |
| `--first`             | -         | Opening hemistich (2+ words)                                   |
| `--couplets`          | 7         | Couplets per poem (maximum 8)                                  |
| `--n`, `--best-of`    | 2, 6      | Poems returned, poems generated                                |
| `--cands`             | 8         | Candidate couplets sampled per step                            |
| `--temp`, `--top-p`   | 0.8, 0.92 | Sampling control                                               |
| `--syl`, `--tol`      | 0, 2      | Forced syllables per hemistich (0 = model decides), tolerance  |
| `--pair`              | off       | Masnavi mode: both hemistichs rhyme                            |
| `--style-weight`      | 0         | Rerank by closeness to the real poet (try 0.3)                 |
| `--min-word-count`    | 3         | Minimum corpus count for a word to be allowed                  |
| `--no-lexicon`        | off       | Disable the vocabulary restriction                             |
| `--max-seconds`       | 90        | Time limit per poem                                            |
| `--seed`, `--ckpt`    | -1, auto  | Random seed, checkpoint path                                   |
| `--out`               | auto      | Output file                                                    |

## 🤖 Telegram bot

~~~mermaid
sequenceDiagram
    participant U as User
    participant B as bot.py
    participant C as core.py
    participant L as asyncio.Lock
    participant S as generate_fast.py subprocess
    U->>B: choose poet, form, prompt
    B->>C: spend credits, build command
    B->>L: wait for turn, queue position shown
    L-->>B: acquired
    B->>S: spawn and stream progress
    alt finished in time
        S-->>B: output file
        B->>C: parse and save request
        B-->>U: poems
    else cancel, timeout or error
        B->>S: kill
        B->>C: refund credits
        B-->>U: message with new and menu buttons
    end
~~~

- **One generation at a time** through a global `asyncio.Lock`; waiting users see their queue position and can cancel while queued.
- **Process isolation:** each job is a fresh subprocess, so cancel and timeout are a hard kill and GPU memory is freed after every job (the price is a model load per request).
- **Timeout:** `300 + GEN_TIMEOUT_PER x poems` seconds.
- **Credits:** debited when a job is accepted, **refunded** on cancel, timeout, empty result, non-zero exit or crash. At most 100 poems per request; credit requests have a 10-minute cooldown.
- **Live progress** is read from the generator's output (`candidate i/N`).
- **Admin tools:** `/addcredit`, `/stats`; everyone has `/start`, `/menu`, `/help`, `/myid`.
- **Operations:** rotating logs, audit events (`GENERATE_REQUEST`, `START`, `DONE`, `FAILED`, `CANCELLED`, `CRASH`), optional proxy.

~~~bash
cp .env.example .env     # then edit
python bot.py
~~~

| Variable          | Meaning                                              |
| ----------------- | ---------------------------------------------------- |
| `BOT_TOKEN`       | Telegram bot token                                   |
| `ADMIN_IDS`       | Comma-separated admin user IDs                       |
| `PROXY_URL`       | Optional proxy for Telegram                          |
| `START_CREDITS`   | Credits for new users (default 200, `-1` unlimited)  |
| `GEN_TIMEOUT_PER` | Seconds allowed per poem (default 90)                |
| `COLOR_BUTTONS`   | Set `0` to disable coloured buttons                  |

## 📁 Project layout

~~~
├── poet.py             # data, model, loader, training, generation CLI
├── poet_text.py        # text normalization, rhyme detection, syllable heuristic, prose cleaning
├── ops.py              # Triton kernels + PyTorch fallbacks + self-test
├── stylekit.py         # style features and distance
├── stylecheck.py       # compare generated poems with a real poet
├── bot.py              # Telegram interface and job control
├── core.py             # env, logging, credits, command builder, output parser
├── texts.py            # bot messages
├── textutil.py         # input validation
├── generate_fast.py    # adapter between the bot and poet.py gen
├── requirements.txt
├── .env.example
├── training_curves.png
└── training_curves_smoke.png
~~~

## 🛡 Reliability

| Failure                         | Handling                                                                        |
| ------------------------------- | ------------------------------------------------------------------------------- |
| Crash during a checkpoint write | Atomic temp-file + rename; the 2 newest checkpoints are kept                    |
| Corrupt newest checkpoint       | Falls back to the previous one                                                  |
| NaN / Inf gradients             | Step skipped; abort with instructions after 50 in a row                         |
| CUDA out-of-memory              | Retry; abort with advice after 5                                                |
| Triton missing or wrong         | Startup self-test, automatic PyTorch fallback                                   |
| Suspended machine               | Each step adds at most 120 s to the elapsed budget                              |
| Resume                          | Restores model, optimizer, EMA, step, elapsed time, best score, patience        |
| Prose download fails            | Cached downloads are reused; run the same command again                         |
| Poem cannot satisfy constraints | Retries, temperature raise, backtracking, deadline; returns "no valid poem"     |
| Bot job hangs or is cancelled   | Process killed, credits refunded, temp file removed                             |
| Secrets in git                  | `.gitignore` covers `.env`, `bot_data/`, `logs/`, `poems/`, `*.pt`, data        |

## ⚖️ Design trade-offs and limitations

| Decision                  | Benefit                                                   | Cost                                              |
| ------------------------- | --------------------------------------------------------- | ------------------------------------------------- |
| Train from scratch        | Full control, tailored tokenizer and control tokens       | Less general knowledge than large models          |
| Small models              | Train on one consumer GPU                                 | Limited fluency ceiling                           |
| Verify-and-resample       | Simple, model-agnostic, hard guarantees                   | Rejected samples cost compute                     |
| Couplet-level generation  | Constraints checked and undone per couplet                | K candidate rows per step                         |
| Lexicon restriction       | Removes typos and non-words                               | Cannot produce rare but valid words               |
| Subprocess per bot job    | Hard kill, clean GPU, isolation                           | Model load on every request                       |
| Time-based LR schedule    | Always finishes on the time budget                        | Runs at different speeds are not step-identical   |

**Known limitations**

- The syllable counter is a heuristic (±1 to 2); it approximates meter and does not verify *arud*.
- Style features and the archaic-word list are heuristic.
- Poems are capped at 8 couplets and 512 tokens of context.
- Perplexity is not a measure of literary quality.
- Weights and datasets are not included; check dataset licences before redistribution.

## 🛠 Troubleshooting

| Problem                          | Fix                                                                  |
| -------------------------------- | -------------------------------------------------------------------- |
| `CUDA not available`             | Install the CUDA build of PyTorch that matches your driver           |
| Triton not installed             | Fine: PyTorch fallbacks are used                                     |
| Data step cannot find the archive | Put `ganjoor-data.tar.zst` next to `poet.py`                        |
| Download failed                  | Run the same command again; finished downloads are cached            |
| Out of memory during training    | Close GPU programs or use `--batch-tokens 24576`                     |
| NaN gradients 50 times           | Delete the newest `ck_*.pt` in the stage folder and run again        |
| "poet is not a known tag"        | The poet name must match a tag in `data/poets.txt`                   |
| No valid poem                    | Try another rhyme, higher `--best-of`, or `--tol 3`                  |
| Bot will not start               | Check `.env` for `BOT_TOKEN` and `ADMIN_IDS`                         |

## 🔒 Security and licensing

- Never commit `.env`, `bot_data/`, `logs/` or `poems/`: they hold secrets and user data.
- The Ganjoor archive and prose corpora keep their own licences; check them before redistributing data or weights.

## 🤝 Contributing

Issues and pull requests are welcome. Run `python -u poet.py selftest` before opening a PR.

---

## 🇮🇷 فارسی

<div dir="rtl">

### درباره پروژه

مدل زبانی تولید شعر فارسی که از صفر با PyTorch ساخته شده است. شعر فارسی ساختار سختی دارد: **قافیه**، **ردیف**، مصرع‌های جفت و وزن. مدل زبانی معمولی این‌ها را فقط آماری یاد می‌گیرد و زیاد خراب می‌کند. این پروژه مسئله را در سه لایه حل می‌کند:

1. **بازنمایی:** هر شعر با توکن‌های کنترلی (شاعر، قالب، قافیه، ردیف، تعداد هجا) کدگذاری می‌شود، پس ساختار را می‌توان هنگام تولید «درخواست» کرد.
2. **مدل:** ترنسفورمر فشرده با معماری شبیه Llama (RMSNorm، RoPE، GQA، QK-Norm، SwiGLU) که ابتدا روی نثر فارسی و سپس روی اشعار گنجور آموزش می‌بیند. تابع خطا روی جای قافیه و ردیف وزن بیشتری دارد.
3. **رمزگشایی:** تولید بیت‌به‌بیت با بررسی سخت قافیه، ردیف، وزن تقریبی، واژگان و تکرار، همراه با تلاش دوباره و بازگشت به عقب.

هیچ وزن از پیش آموزش‌دیده‌ای استفاده نشده است.

### ویژگی‌ها

- پنج اندازه مدل از ۳۸ تا ۲۰۲ میلیون پارامتر و انتخاب خودکار اندازه روی GPU شما (`--size auto`)
- آموزش مقاوم: ذخیره امن، ادامه با اجرای دوباره همان دستور، EMA، توقف با `Ctrl+C` یا فایل `STOP`
- هسته‌های Triton اختیاری که با خودآزمایی راه‌اندازی می‌شوند و در صورت مشکل خودکار به PyTorch برمی‌گردند
- بات تلگرام با صف، پیشرفت زنده، لغو، مهلت زمانی، اعتبار کاربر و بازگشت خودکار اعتبار

### شروع سریع

</div>

~~~bash
git clone https://github.com/alirezaseza/Persian-Poetry-Generation.git
cd Persian-Poetry-Generation
pip install -r requirements.txt
python -u poet.py selftest
python poet.py gen --poet حافظ --form غزلیات
~~~

<div dir="rtl">

### نکته‌ها

- وزن‌های آموزش‌دیده و داده‌ها در این مخزن نیستند. برای آموزش، فایل `ganjoor-data.tar.zst` را کنار `poet.py` بگذارید.
- شمارش هجا یک تخمین است (خطای ±۱ تا ۲) و عروض را دقیق بررسی نمی‌کند.
- فایل `.env` و پوشه‌های `bot_data/`، `logs/` و `poems/` را هرگز commit نکنید.
- پیش از انتشار داده یا وزن‌ها، مجوز مجموعه‌داده‌ها را بررسی کنید.

</div>
