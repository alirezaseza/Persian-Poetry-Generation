<div align="center">

# Persian Poetry Generation

### A from-scratch Persian poetry language model with constraint-verified decoding

**Prose-pretrained, Ganjoor-finetuned decoder-only Transformer (Llama-style, GQA + RoPE + RMSNorm + SwiGLU, 38 M – 202 M parameters) whose output is accepted only if it passes deterministic checks for rhyme, refrain, repetition and estimated rhythm.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-optional%20kernels-76B900)
![Tokenizer](https://img.shields.io/badge/tokenizer-BPE%2016k-informational)
![Pretrained weights](https://img.shields.io/badge/pretrained%20weights-none%20(from%20scratch)-success)
![Telegram](https://img.shields.io/badge/serving-Telegram%20bot-2CA5E0?logo=telegram&logoColor=white)

[Architecture](#architecture) · [Data](#text-representation-and-data-pipeline) · [Model](#model) · [Training](#training) · [Inference](#constrained-inference) · [Results](#training-results) · [Quick start](#quick-start) · [CLI](#cli-reference) · [Bot](#telegram-bot) · [فارسی](#خلاصه-فارسی)

</div>

---

## Table of contents

1. [Project model](#project-model)
2. [Architecture](#architecture)
3. [Text representation and data pipeline](#text-representation-and-data-pipeline)
4. [Model](#model)
5. [Training](#training)
6. [Constrained inference](#constrained-inference)
7. [Style analysis](#style-analysis)
8. [Training results](#training-results)
9. [Quick start](#quick-start)
10. [CLI reference](#cli-reference)
11. [Telegram bot](#telegram-bot)
12. [Repository layout](#repository-layout)
13. [Limitations](#limitations)
14. [License](#license)
15. [خلاصه فارسی](#خلاصه-فارسی)

---

## Project model

The repository covers the *entire* path from raw corpus to verified poem — it uses **no pretrained model weights**. Three mechanisms cooperate:

| Mechanism | What it does |
|---|---|
| **Structured representation** | Poet, form, *qafiye* (rhyme), *radif* (refrain) and a syllable target are encoded as special tokens at the head of every poem, so generation is *controllable*. |
| **Autoregressive LM** | Learns Persian lexicon and style: first from large prose (85 % of pretraining batches), then from poetry. |
| **Deterministic verification** | Each couplet candidate is checked against structure, rhyme, refrain, repetition and a heuristic rhythm estimate before it is accepted. |

> The neural network *proposes*; the surrounding decoder *decides*.

## Architecture

```mermaid
flowchart TB
    subgraph DATA["Corpus preparation"]
        G["Ganjoor archive<br/>ganjoor-data.tar.zst"] --> GP["Extraction · cleaning · filters"]
        P["Wikisource · Wikipedia · naab"] --> PP["Prose normalisation + classic-word filter"]
        GP --> TOK["BPE tokenizer (16k) + structural tokens"]
        PP --> TOK
        TOK --> ARR["uint16 token streams + offsets (memmap)"]
    end
    subgraph TRAIN["Training (resumable)"]
        ARR --> PRE["Stage 1 · pretrain (85% prose)"]
        PRE --> FT["Stage 2 · finetune (15% prose)"]
        FT --> ST["Stage 3 · style (optional)"]
        ST --> CK["Atomic checkpoints + EMA"]
    end
    subgraph INFER["Generation"]
        CK --> M["PoetGPT"]
        CTRL["poet · form · qafiye · radif · syllables"] --> DEC["Couplet-level candidate sampler"]
        M --> DEC
        DEC --> V["Validators"]
        V --> R["Rank by mean log-prob (+ optional style distance)"]
        R --> OUT["Poems"]
    end
    BOT["Telegram bot"] --> AD["generate_fast.py"] --> CLI["poet.py gen"] --> M
```

### Code map

| File | Responsibility |
|---|---|
| `poet.py` | Everything central: Ganjoor loader, corpus build, tokenizer, `PoetGPT`, loaders, training, EMA, checkpoints, KV-cache generation, validators, CLI (`main()`) |
| `poet_text.py` | Torch-free text utilities and the prose downloader/cleaner (runs as a light subprocess so worker processes need not import PyTorch) |
| `textutil.py` | Hemistich cleaning, rhyme and syllable helpers |
| `ops.py` | Optional **Triton** kernels (RMSNorm, SwiGLU, fused cross-entropy) with PyTorch reference implementations and runtime self-test |
| `stylekit.py`, `stylecheck.py` | Heuristic register features and comparison of generated poems against a real-poem baseline |
| `bot.py`, `core.py`, `texts.py` | Telegram bot, credit/user state and command construction, FA/EN message catalogue |
| `generate_fast.py` | Compatibility adapter: legacy bot options → current `poet.py gen` |

## Text representation and data pipeline

A poem is a single token sequence with explicit structure:

```text
<|poem|> POET <|sep|> FORM <|rhy|> QAFIYE [<|rad|> RADIF] <|sNN|> <|n|>
hemistich_a <|m|> hemistich_b <|n|>
hemistich_a <|m|> hemistich_b <|n|>
…
<|end|>
```

| Token | Meaning |
|---|---|
| `<\|poem\|>` / `<\|end\|>` | Start / end of a poem record |
| `<\|sep\|>` | Separates poet from form |
| `<\|rhy\|>` / `<\|rad\|>` | Introduce qafiye / radif conditions |
| `<\|s6\|> … <\|s22\|>` | Target syllable count per hemistich (17 tokens) |
| `<\|m\|>` | Hemistich separator inside a couplet |
| `<\|n\|>` | Couplet / header terminator |
| `<\|prose\|>` | Marks prose training windows |
| `<\|pad\|>`, `<\|unk\|>` | Padding / unknown |

Tokenizer: **BPE with a 16 000-entry vocabulary and 27 special tokens** (10 structural + 17 syllable). The model's embedding table is padded up to a multiple of 64 rows.

### Poetry preparation (Ganjoor)

Poems are read from the compressed archive (or an existing parsed cache); verse positions are paired into couplets and both hemistichs normalised (Arabic→Persian character variants, ZWNJ handling, diacritic removal, unsupported-character filtering). Then:

1. **Near-duplicate suppression** — couplets are hashed (spaces/ZWNJ normalised); a poem is dropped when ≥ 60 % of its couplets were already seen.
2. **Rare-token cleanup** — couplets with one-off words are removed; poems must keep enough couplets.
3. **Rhythm consistency** — estimated syllable counts are compared with each poem's median (skipped automatically if the estimator looks too noisy on the corpus).
4. **Rhyme analysis** — qafiye/radif inferred; couplets violating a sufficiently consistent pattern are removed; rhyme-dependent forms without detectable rhyme are excluded.

Rare poet/form labels map to `ناشناس` / `متفرقه`. **Per-poet sampling weights** (e.g. Hafez 6, Saadi 5, Molavi 3 …) are **capped** (`--wcap`, default 2.0) so prolific poets don't dominate the stream; poet masking also trains the model to write without a poet identity.

### Prose preparation

Wikisource, Wikipedia and the `SLPL/naab` corpus (Hugging Face; may require login) are downloaded with retry/back-off and resumable transfers, paragraph-normalised, and kept only if at least `--classic-min` (default **0.85**) of their words are known from the poems — prose widens language coverage without drifting to modern register. Prose is capped at ≈ 75 M cleaned characters per training hour (minimum 450 M).

### Storage and sampling

Encoded data is stored as concatenated `uint16` arrays plus start offsets and read through **NumPy memmap**; a background loader samples fixed-length windows and feeds pinned batches to the GPU. The **validation split is poem-level and deterministic**, so no poem straddles train and validation.

### Syllable estimator

Persian orthography omits short vowels, so the counter is a **heuristic estimate** (not aruz scansion). It serves as a corpus filter, a conditioning token and a tolerance-based decoding constraint (`--tol`, default 2).

## Model

Decoder-only, pre-norm Transformer with Llama-style components:

```mermaid
flowchart LR
    T["Token ids"] --> E["Tied embedding"]
    E --> N1["RMSNorm"] --> Q["Fused QKV"] --> QK["QK-norm"] --> R["RoPE"] --> A["Causal GQA"] --> RS1["+ residual"]
    RS1 --> N2["RMSNorm"] --> F["Fused gate/up → SwiGLU"] --> RS2["+ residual"]
    RS2 --> FN["Final RMSNorm"] --> H["Tied LM head"] --> L["Logits"]
```

Query/key vectors are normalised per head before rotary embedding. Grouped-query attention uses fewer KV heads than query heads, and the KV cache stores **un-expanded** K/V, so incremental-decoding memory scales with KV-head count. Embedding and output projection are **tied**.

| Size | Width | Layers | Q / KV heads | FFN | Parameters |
|---|---:|---:|---:|---:|---:|
| `small` | 512 | 10 | 8 / 4 | 1 408 | 37.7 M |
| `base` | 640 | 12 | 10 / 5 | 1 728 | 64.9 M |
| `large` | 768 | 12 | 12 / 6 | 2 048 | 90.2 M |
| `xl` | 896 | 14 | 14 / 7 | 2 432 | 139.7 M |
| `xxl` | 1 024 | 16 | 16 / 8 | 2 752 | 202.1 M |

Context length **512**, head dimension **64**, RoPE θ = 10 000. `--size auto` (default) **benchmarks each size on the local CUDA GPU** (≈ 1–2 min) and picks the largest one that (a) fits in free memory (≈ 20 bytes/parameter: fp32 weights + grads + AdamW + EMA), (b) reaches at least `--min-ratio` (default 12) training tokens per parameter in the time budget, and (c) sees the data at most ≈ 6 epochs. The choice is cached in `poet3/size.txt`; delete it to re-measure.

### Loss

```text
w_t = 1 + rhyme_w · 1[ target_t is <|n|> or a rhyme-position token ]
L   = Σ w_t · NLL_t / #targets            (rhyme_w = 1.0 → those targets count double)
```

Reported validation NLL/perplexity is **unweighted**, so it is not polluted by the training-only weighting.

## Training

### Curriculum

| Stage | Prose share | Dropout | Peak LR | Starts from |
|---|---:|---:|---:|---|
| `pretrain` | 85 % | 0.05 | 6e-4 | random init |
| `finetune` | 15 % | 0.15 | 1.5e-4 | `pretrain/best.pt` |
| `style` | 15 % | 0.15 | 1.5e-4 | `finetune/best.pt` |

`--hours` (default **16**) is split by `--pre-frac` (default **0.65**) between pretraining and finetuning. Without prose data the pretrain stage is skipped. Early stopping uses `--patience` (default 5 evals).

`all` runs *data → pretrain → finetune* and then writes four sample generations (Hafez, Saadi, Molavi, unconditioned ghazal) to `poet3/final_poems.txt`. The **`style` stage is not part of `all`**; run it explicitly with `python -u poet.py train --stage style`. Per-stage CSV logs go to `poet3/logs/`.

### Optimisation and efficiency

* AdamW, gradient clipping, gradient accumulation toward `--batch-tokens` (default 49 152 tokens/step).
* bf16 where supported, otherwise fp16 + loss scaling; TF32 enabled where available.
* **EMA weights** maintained next to raw weights; evaluation reports both.
* Micro-batch size **auto-tuned** to free device memory.
* Time-based scheduling: a run respects its wall-clock budget on any hardware (but is not bit-reproducible across hardware, kernels or loader timing).
* **Optional Triton kernels** (`ops.py`) for RMSNorm, SwiGLU and fused cross-entropy, including backward passes. A start-up self-test compares outputs and gradients with the PyTorch references; on any mismatch or if Triton is absent, PyTorch is used.

### Checkpoint safety and resume

A checkpoint (`ck_<step>.pt`) contains model, optimiser and EMA state, step counters, elapsed-time budget, best validation score and early-stop metadata. Writes go to a temporary file then rename (**atomic**); the two newest are kept, and the loader falls back to an older valid checkpoint if the newest is damaged. `best.pt` per stage is what generation loads. **Re-running the same command resumes.** Training curves are rendered to `training_curves.png`.

Working directory: `poet3/` next to `poet.py` (override with the `POET_DIR` environment variable); `--smoke` uses `poet3_smoke/`.

## Constrained inference

Every couplet is a *search unit*, not a free-running continuation.

```mermaid
flowchart TD
    H["Conditioning header<br/>(poet, form, qafiye, radif, syllables)"] --> PF["Prefill once → replicate KV cache"]
    PF --> S["Sample --cands candidate couplets in parallel"]
    S --> D["Decode hemistich pair"]
    D --> V["Validate: lexicon · size · repetition · rhyme/refrain · rhythm"]
    V --> Q{"any valid?"}
    Q -- yes --> RK["Rank by mean token log-prob"] --> AP["Append couplet"] --> M{"enough couplets?"}
    M -- no --> S
    M -- yes --> OUT["Poem"]
    Q -- no --> RC["Raise temperature · retry · backtrack one couplet"] --> S
```

1. **Conditioning** — build or sample a header; if the form permits, the model can infer missing rhyme metadata.
2. **Prefill + KV cache** — the shared prefix is processed once and its cache replicated across candidates (the cached path is verified equal to full forward in `selftest`).
3. **Token-level restrictions** — enforce separator/terminator order; bound line length.
4. **Couplet validation** (table below).
5. **Selection** — discard invalid candidates, rank valid ones by mean log-probability.
6. **Recovery** — if nothing passes, raise temperature and retry; repeated failure backtracks by removing the last accepted couplet. A per-poem wall-clock limit applies (`--max-seconds`, default 90).
7. **Poem ranking** — generate `--best-of` complete poems, keep the best `--n`; optionally re-rank by style distance (`--style-weight`, try 0.3).

| Constraint | Purpose |
|---|---|
| Structure | exactly one hemistich separator, correct couplet termination |
| Length / shape | bounded word counts, balanced hemistich lengths |
| **Lexicon** | only words seen ≥ `--min-word-count` (default 3) times in the poems (`--no-lexicon` to disable) |
| **Rhyme & refrain** | final word must satisfy qafiye / radif |
| **Matla'** | opening couplet obeys the rhyme condition (supported forms) |
| **Masnavi pair-rhyme** | with `--pair`, both hemistichs of each couplet must rhyme |
| Repetition | rejects repeated words/phrases and heavy overlap with earlier lines |
| **Rhythm estimate** | syllable estimate within ±`--tol` of target (`--syl` to force) |

These are explicit computational checks — **not** a proof of poetic quality or exact classical meter.

## Style analysis

`stylekit.py` computes heuristic register features: archaic function-word ratio, lexical rarity, rare-word share, type-token ratio, mean hemistich length and rhyme-ending diversity. `stylecheck.py` compares generated poems against a baseline from real poems of the same poet/form:

```bash
python stylecheck.py --poet حافظ --form غزلیات  poems_a.txt poems_b.txt   # lower distance = closer register
```

The distance is descriptive. It is **not** a validated literary-quality or authorship-authenticity metric.

## Training results

Values below are **read off the committed `training_curves.png`** (plotted window ≈ hour 8.4 → 20.6 on the training clock, covering the tail of pretraining, the finetune stage and a short final stage; throughput ≈ 19–21 k tokens/s). They are eyeballed from the plot — treat as approximate:

| Point | Validation perplexity on poems (EMA) |
|---|---:|
| Start of plotted window (pretrain) | ≈ 30.5 |
| End of pretrain | ≈ 28.8 |
| Best during finetune | ≈ 26.0 |
| Final point on the plot | ≈ 26.1 |

![training curves](training_curves.png)

*(`training_curves_smoke.png` is the output of the short `--smoke` run.)*

## Quick start

**Requirements:** Python 3.10+; PyTorch matching your CPU/CUDA; `numpy`, `tokenizers`, `huggingface_hub`, `pyarrow`, `zstandard`, `matplotlib` (see `requirements.txt`); the **Ganjoor archive** `ganjoor-data.tar.zst` placed next to `poet.py` (or in Downloads) for training; Triton and a bot token are optional.

```bash
git clone https://github.com/alirezaseza/Persian-Poetry-Generation.git
cd Persian-Poetry-Generation
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -u poet.py selftest          # ~30 s: model, KV-cache equivalence, text utils
python -u poet.py all --smoke       # tiny end-to-end run (0.2 h) into poet3_smoke/
python -u poet.py all --hours 16    # real run; re-run the same command to resume
```

Generate (needs a trained `poet3/finetune/best.pt` or `--ckpt`):

```bash
python -u poet.py gen --poet حافظ --form غزلیات --qafiye ان --radif ما --n 3 --best-of 8
python -u poet.py gen --poet مولانا --pair --couplets 9 --style-weight 0.3
python -u poet.py gen --first "<your first hemistich, 2+ words>" --n 2   # continue from your own opening line
```

## CLI reference

`python poet.py {data|train|gen|all|selftest} [archive] [options]`

| Command | Role |
|---|---|
| `selftest` | Validates model, text utils and incremental KV-cache behaviour |
| `data [archive]` | Prepare corpus (poems, prose, tokenizer, arrays) |
| `train` | Train one stage (`--stage pretrain`, `finetune` or `style`), or pretrain→finetune when no stage is given |
| `all` | Data → pretrain → finetune → sample poems (`final_poems.txt`) |
| `gen` | Constrained generation |

| Training option | Default | Meaning |
|---|---:|---|
| `--hours` | 16 | Total wall-clock training budget |
| `--pre-frac` | 0.65 | Share of hours spent on prose pretraining |
| `--size` | `auto` | `auto`, `small`, `base`, `large`, `xl`, `xxl` |
| `--min-ratio` | 12 | Auto-size: minimum tokens per parameter |
| `--batch-tokens` | 49 152 | Tokens per optimiser step |
| `--lr` | stage default | Override peak LR |
| `--eval-every` | auto | Evaluation interval (steps) |
| `--patience` | 5 | Finetune early stopping |
| `--wcap` | 2.0 | Cap on per-poet sampling weight |
| `--prose-mix` | stage default | Override prose share |
| `--prose-chars` | auto | Prose character cap |
| `--classic-min` | 0.85 | Prose must be this fraction “classical” words |
| `--no-prose`, `--rebuild`, `--smoke`, `--no-lexicon` | off | Switches |

| Generation option | Default | Meaning |
|---|---:|---|
| `--poet`, `--form` | – , `غزلیات` | Conditioning |
| `--qafiye`, `--radif` | auto | Rhyme / refrain constraints |
| `--first` | – | Fixed first hemistich (2+ words) |
| `--n` / `--best-of` | 2 / 6 | Poems returned / poems generated |
| `--couplets` | 7 | Couplets per poem |
| `--cands` | 8 | Candidate couplets per step |
| `--temp`, `--top-p` | 0.8, 0.92 | Sampling |
| `--syl`, `--tol` | 0, 2 | Syllable target (0 = model decides) / tolerance |
| `--pair` | off | Masnavi pair-rhyme mode |
| `--style-weight` | 0.0 | Re-rank by closeness to real poet's register |
| `--max-seconds` | 90 | Per-poem time limit |
| `--seed`, `--ckpt`, `--out` | – | Reproducibility, checkpoint, output file |

`python poet.py <command> --help` always reflects the checked-out revision.

## Telegram bot

```mermaid
sequenceDiagram
    participant U as User
    participant B as bot.py
    participant C as core.py
    participant A as generate_fast.py
    participant P as poet.py gen
    U->>B: choose poet kind / options
    B->>C: validate prompt · check & debit credits
    C->>A: build CLI (legacy options)
    A->>P: translate to current flags
    P-->>B: progress + output file
    B->>C: parse · save · refund on failure
    B-->>U: poems
```

* **Kinds:** Hafez (ghazal/other), Ferdowsi (random story form), Masnavi, Molavi (random Masnavi daftar), and *Mix* of all poets (ghazal-only or masnavi-only). Optional user-provided first hemistich, validated by `textutil.clean_hemistich`.
* **Credits:** each poem costs one credit; `START_CREDITS` (default 200, `-1` = unlimited); hard cap 10¹² per user; admins are unlimited; ≤ 100 poems per request; credit-request cool-down 600 s; failed jobs are **refunded**.
* **Process isolation:** every request runs `generate_fast.py` as a subprocess, streamed with progress and killed on cancel or timeout (`300 + GEN_TIMEOUT_PER × poems` seconds). This isolates memory and cancellation at the cost of model-load time per job.
* **Commands:** `/start`, `/menu`, `/help`, `/myid`; admin: `/addcredit`, `/stats`. UI in **Persian and English**.
* **Logging** redacts the bot token (HTTP-client URL logging is silenced). Users, logs and results live in `bot_data/`, `logs/`, `poems/` (git-ignored).

`.env` variables: `BOT_TOKEN`, `ADMIN_IDS`, `PROXY_URL`, `START_CREDITS`, `GEN_TIMEOUT_PER`, optional `COLOR_BUTTONS=0`.

```bash
cp .env.example .env && python bot.py
```

> `core.py` still passes legacy flags (`--polish`, `--top-k`, `--rep`, `--retries`, `--max-tokens`); `generate_fast.py` deliberately ignores them and maps the supported ones (`--min-couplets` → `--couplets`, `--pair-rhyme` → `--pair`, …) to `poet.py gen`.

## Repository layout

```text
Persian-Poetry-Generation/
├── poet.py              # model · data · training · generation · CLI
├── poet_text.py         # text utils + prose downloader/cleaner
├── textutil.py          # hemistich cleaning, rhyme/syllable helpers
├── ops.py               # optional Triton kernels + self-test
├── stylekit.py / stylecheck.py
├── bot.py / core.py / texts.py / generate_fast.py
├── training_curves.png / training_curves_smoke.png
├── requirements.txt · .env.example · .gitignore
└── (generated, git-ignored) poet3/ poet3_smoke/ bot_data/ logs/ poems/ *.pt
```

## Limitations

* The syllable counter is heuristic; exact **aruz** scansion is not implemented.
* Verification proves *constraints*, not meaning, coherence or literary merit.
* Context is 512 tokens; long poems rely on couplet-by-couplet decoding.
* Style distance is a descriptive heuristic only.
* Training is not bit-reproducible across hardware; prose sources require network access (naab may need a Hugging Face login).
* Model weights, the Ganjoor archive and prose caches are **not** in the repository.

## License

No `LICENSE` file is currently included. Ganjoor texts and Wikimedia/naab corpora have their own licences — review them before redistributing data or weights trained on them.

---

## خلاصه فارسی

**Persian Poetry Generation** یک مدل زبانی شعر فارسی است که **از صفر** (بدون وزن‌های پیش‌آموزش‌دیده) آموزش می‌بیند:

- **داده:** آرشیو گنجور + نثر ویکی‌نبشته/ویکی‌پدیا/naab (فقط پاراگراف‌هایی که ≥ ۸۵٪ واژگانشان در شعر کلاسیک دیده شده).
- **نمایش:** در ابتدای هر شعر شاعر، قالب، قافیه، ردیف و تعداد هجا به‌صورت توکن می‌آید؛ پس تولید قابل‌کنترل است.
- **مدل:** ترنسفورمر فقط‌دیکودر (RMSNorm، RoPE، توجه گروهی GQA، SwiGLU) از ۳۷٫۷ تا ۲۰۲ میلیون پارامتر، با کانتکست ۵۱۲.
- **آموزش:** پیش‌آموزش روی نثر ← فاین‌تیون روی شعر ← (اختیاری) مرحلهٔ سبک؛ با EMA، چک‌پوینت اتمیک و ازسرگیری خودکار.
- **استنتاج:** هر بیت جداگانه نمونه‌برداری و **راستی‌آزمایی** می‌شود (قافیه، ردیف، تکرار، وزن تقریبی، واژگان مجاز) و در صورت شکست، دما بالا می‌رود یا بیت قبلی حذف می‌شود.
- **ربات تلگرام:** حافظ، فردوسی، مثنوی، مولانا و ترکیبی؛ سیستم اعتبار با بازپرداخت در خطا.

```bash
python -u poet.py selftest
python -u poet.py all --smoke
python -u poet.py all --hours 16
python -u poet.py gen --poet حافظ --form غزلیات --n 3 --best-of 8
```

> ⚠️ شمارندهٔ هجا تخمینی است و عروض دقیق پیاده‌سازی نشده؛ قبولی در راستی‌آزمایی به معنای کیفیت ادبی تضمین‌شده نیست.
