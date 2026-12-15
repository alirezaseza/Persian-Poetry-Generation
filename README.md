<div align="center">

# Persian Poetry Generation

**A from-scratch Persian poetry language model with a structured corpus pipeline, decoder-only Transformer and constraint-driven inference.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-optional-76B900)
![Telegram](https://img.shields.io/badge/Telegram-bot-2CA5E0?logo=telegram&logoColor=white)

[Architecture](#architecture) · [Corpus pipeline](#corpus-pipeline) · [Model](#model-and-training) · [Inference](#constrained-inference) · [Quick start](#quick-start) · [CLI](#command-line-interface) · [فارسی](#فارسی)

</div>

---

## Contents

- [Project model](#project-model)
- [Architecture](#architecture)
- [Text representation](#text-representation)
- [Corpus pipeline](#corpus-pipeline)
- [Model and training](#model-and-training)
- [Training operations and recovery](#training-operations-and-recovery)
- [Constrained inference](#constrained-inference)
- [Style analysis](#style-analysis)
- [Telegram serving layer](#telegram-serving-layer)
- [Quick start](#quick-start)
- [Command-line interface](#command-line-interface)
- [Runtime dependencies](#runtime-dependencies)
- [Limitations](#limitations)

## Project model

The repository implements a Persian poetry generation pipeline from data preparation through model training to constrained inference. It does not depend on pretrained model weights. The system combines three distinct mechanisms:

1. **Structured representation** encodes poet, poetic form, qafiye, radif and a syllable-count target in the token stream.
2. **Autoregressive language modeling** learns Persian lexical and stylistic patterns from prose pretraining followed by poetry-focused training.
3. **Deterministic validation** checks generated couplets against structural, rhyme, repetition and heuristic rhythm constraints before accepting them.

The neural model proposes text. The surrounding decoding system decides whether a candidate satisfies the configured constraints.

## Architecture

~~~mermaid
flowchart TB
    subgraph DATA["Corpus preparation"]
        G["Ganjoor archive"] --> GP["Poem extraction / cleaning"]
        P["Prose sources"] --> PP["Prose normalization"]
        GP --> TOK["BPE tokenizer + structural tokens"]
        PP --> TOK
        TOK --> ARR["Contiguous token arrays + offsets"]
    end
    subgraph TRAIN["Model training"]
        ARR --> PRE["Prose pretraining"]
        PRE --> FT["Poetry finetuning"]
        FT --> EMA["EMA / raw evaluation"]
        EMA --> CKPT["Atomic checkpoints"]
    end
    subgraph INFER["Generation"]
        CKPT --> MODEL["PoetGPT"]
        PROMPT["Poet / form / rhyme controls"] --> DEC["Couplet candidate sampler"]
        MODEL --> DEC
        DEC --> VALID["Text and structure validators"]
        VALID --> RANK["Candidate scoring / recovery"]
        RANK --> OUT["Poem output"]
    end
    BOT["Telegram bot"] --> ADAPTER["generate_fast.py"]
    ADAPTER --> CLI["poet.py CLI"]
    CLI --> MODEL
~~~

### Code boundaries

| Area | Files | Responsibility |
|---|---|---|
| Main pipeline | poet.py | Corpus preparation, tokenizer/model orchestration, training, evaluation, generation and CLI |
| Text processing | poet_text.py, textutil.py | Persian normalization, poem/prose cleaning, rhyme and syllable helpers |
| Kernel operations | ops.py | Optional Triton RMSNorm, SwiGLU and fused cross-entropy with PyTorch references |
| Style analysis | stylekit.py, stylecheck.py | Heuristic poetic-register features and comparison against a corpus baseline |
| Bot core | bot.py, core.py, texts.py | Telegram interaction, credits, request validation, process control and localized messages |
| Compatibility adapter | generate_fast.py | Maps bot command options to the current poet.py generation CLI |

## Text representation

A poem is represented as one token sequence with explicit structural markers:

~~~text
<|poem|> poet <|sep|> form <|rhy|> qafiye [<|rad|> radif] <|s12|> <|n|>
hemistich_a <|m|> hemistich_b <|n|>
...
<|end|>
~~~

| Token | Meaning |
|---|---|
| <|poem|> | Begins a poem record |
| <|sep|> | Separates poet metadata from form |
| <|rhy|> | Introduces the qafiye condition |
| <|rad|> | Introduces the radif condition |
| <|sN|> | Encodes the target syllable estimate |
| <|m|> | Separates the two hemistichs of a couplet |
| <|n|> | Terminates a couplet/header |
| <|end|> | Terminates the poem |
| <|prose|> | Marks prose training windows |

The tokenizer is BPE with a 16,000-token vocabulary and 27 structural/syllable special tokens. The text normalization pipeline maps Arabic character variants to Persian forms, normalizes ZWNJ, removes diacritics and filters unsupported characters. Poet/form labels with insufficient corpus frequency map to unknown labels; poet masking also exposes the model to examples without a specific poet identity.

## Corpus pipeline

### Poetry extraction

Ganjoor data is read from the compressed archive or an existing parsed cache. The extraction layer supports structured verse records and plain-text fallback. Verse positions are paired into couplets, then both hemistichs are normalized.

The poem preparation stage applies several corpus filters:

1. **Near-duplicate suppression:** couplets are hashed with spaces and ZWNJ normalized. A poem is discarded when at least 60% of its couplets have already appeared.
2. **Rare-token cleanup:** couplets containing one-off corpus words are removed; poems must retain enough couplets to remain useful.
3. **Rhythm consistency:** estimated syllable counts are compared with each poem's median. The filter is skipped when the syllable estimator appears too noisy across the corpus.
4. **Rhyme analysis:** qafiye and radif are inferred where possible. Couplets that violate a sufficiently consistent rhyme pattern are removed; rhyme-dependent forms without detectable rhyme are excluded.

The resulting records contain poet, form, qafiye, radif and couplet sequences. Poet/form labels with too few examples are mapped to unknown categories. Per-poet sampling weights are capped so high-volume poets do not dominate the training stream.

### Prose preparation

The pipeline can prepare prose from Wikisource, Wikipedia and naab sources. Paragraphs are normalized and filtered against the poetry vocabulary using the configured classic-word coverage threshold. Prose expands language coverage during pretraining; it is not treated as poetry data.

### Token storage and sampling

~~~mermaid
flowchart LR
    POEMS["Prepared poem records"] --> ENC["BPE encoding"]
    PROSE["Clean prose corpus"] --> ENC
    ENC --> BIN["Concatenated uint16 token stream"]
    BIN --> OFF["Poem/window start offsets"]
    OFF --> MAP["NumPy memmap"]
    MAP --> LOADER["Background batch loader"]
    LOADER --> GPU["Pinned batches → GPU"]
~~~

Encoded sequences are stored as contiguous uint16 arrays with offset metadata. NumPy memory mapping avoids loading the entire token corpus into RAM. The loader samples fixed-length windows and uses background workers/queues to prepare batches.

The validation split is deterministic and poem-level: windows from the same poem are not split between training and validation. This reduces direct poem leakage between the two sets.

### Syllable estimation boundary

Persian orthography omits many short vowels. The repository's syllable counter is therefore a heuristic estimate, not a full prosody engine and not exact aruz scansion. It is used as a filtering signal, a conditioning token and a decoding constraint with tolerance.

## Model and training

### Decoder architecture

The model is a decoder-only, pre-norm Transformer with Llama-style components:

~~~mermaid
flowchart LR
    TOK["Token IDs"] --> EMB["Tied embedding"]
    EMB --> N1["RMSNorm"]
    N1 --> QKV["Fused QKV projection"]
    QKV --> QKN["QK normalization"]
    QKN --> ROPE["RoPE"]
    ROPE --> GQA["Causal grouped-query attention"]
    GQA --> RES1["Residual"]
    RES1 --> N2["RMSNorm"]
    N2 --> FFN["Fused gate/up · SwiGLU"]
    FFN --> RES2["Residual"]
    RES2 --> FINAL["Final RMSNorm"]
    FINAL --> HEAD["Tied vocabulary projection"]
    HEAD --> LOGITS["Next-token logits"]
~~~

Each block applies attention and feed-forward residual updates. Query/key normalization is applied per head before rotary position embedding. Grouped-query attention uses fewer key/value heads than query heads. The cache stores unexpanded K/V tensors, so incremental decoding memory scales with KV-head count.

### Model configurations

| Size | Width | Layers | Query / KV heads | FFN width | Parameters |
|---|---:|---:|---:|---:|---:|
| small | 512 | 10 | 8 / 4 | 1,408 | 37.7M |
| base | 640 | 12 | 10 / 5 | 1,728 | 64.8M |
| large | 768 | 12 | 12 / 6 | 2,048 | 90.2M |
| xl | 896 | 14 | 14 / 7 | 2,432 | 139.6M |
| xxl | 1,024 | 16 | 16 / 8 | 2,752 | 202.0M |

The standard context length is 512 tokens and head dimension is 64. Token embeddings and the output vocabulary projection are tied.

### Training objective

Training uses next-token cross-entropy with additional weight near rhyme-bearing positions and couplet terminators:

~~~text
w_t = 1 + rhyme_w × I(target_t is <|n|> or one of the preceding rhyme-position tokens)
L   = sum(w_t × NLL_t) / number_of_targets
~~~

The default rhyme weight is 1.0, so selected targets receive twice the base weight. Logged validation NLL remains unweighted so that perplexity is not conflated with the training-only weighting scheme.

### Curriculum

| Stage | Prose share | Dropout | Peak learning rate | Start point |
|---|---:|---:|---:|---|
| Pretraining | 85% | 0.05 | 6e-4 | Random initialization |
| Finetuning | 15% | 0.15 | 1.5e-4 | Best pretraining checkpoint |
| Style stage | 15% | 0.15 | 1.5e-4 | Best finetuning checkpoint |

If prose data is unavailable, the pretraining stage is skipped. The total training budget is time-based and divided between stages using the configured pretraining fraction.

## Training operations and recovery

### Optimization

- AdamW optimizer with decoupled weight decay.
- Gradient clipping and gradient accumulation.
- bf16 where supported; otherwise fp16 with gradient scaling.
- TF32 enabled where supported.
- Exponential moving average (EMA) weights maintained alongside raw model weights.
- Auto-tuned micro-batch size based on available device memory.
- Optional automatic model-size selection based on measured throughput and memory fit.

### Checkpoint consistency

A checkpoint is a resumable training state, not only a model weight file. It includes model and optimizer state, EMA state, step counters, elapsed-time budget, best validation score and early-stopping metadata.

Writes use a temporary file followed by rename to avoid leaving a partially written checkpoint. The loader can fall back to a previous valid checkpoint when the newest checkpoint is damaged. Re-running the same training command resumes from the available checkpoint state.

Time-based scheduling makes a run respect its wall-clock budget on devices with different throughput. It does not make training bit-for-bit reproducible across hardware, kernel versions or data-loader timing.

### Optional Triton kernels

ops.py provides Triton implementations for RMSNorm, SwiGLU and fused cross-entropy, including backward passes. PyTorch reference implementations remain available. At startup, self-tests compare kernel outputs and gradients against the references; when Triton is unavailable or validation fails, the implementation falls back to PyTorch.

## Constrained inference

The generation engine treats each couplet as a constrained search unit rather than accepting arbitrary next-token output.

~~~mermaid
flowchart TD
    H["Conditioning header"] --> PF["Prefill prompt and KV cache"]
    PF --> SAMPLE["Parallel candidate sampling"]
    SAMPLE --> DECODE["Decode hemistich pair"]
    DECODE --> VALIDATE["Rhyme / rhythm / lexicon / repetition checks"]
    VALIDATE --> PASS{"Any valid candidate?"}
    PASS -- Yes --> RANK["Rank by model score"]
    RANK --> APPEND["Append selected couplet"]
    APPEND --> MORE{"Poem complete?"}
    MORE -- No --> SAMPLE
    MORE -- Yes --> OUTPUT["Return poem"]
    PASS -- No --> RECOVER["Raise temperature / retry / backtrack"]
    RECOVER --> SAMPLE
~~~

### Generation stages

1. **Conditioning:** construct or sample a header containing poet, form, qafiye, radif and syllable target. When supported by the selected form, the model can infer missing rhyme metadata.
2. **Prefill:** process the shared prefix once and replicate the resulting KV cache across candidate sequences.
3. **Token-level restrictions:** enforce structural token order and hemistich boundaries. Generation limits prevent unbounded line lengths.
4. **Couplet validation:** decode each candidate pair and apply lexical, size, repetition, rhyme, refrain and estimated-rhythm checks.
5. **Selection:** discard invalid candidates and rank valid candidates by mean token log-probability.
6. **Recovery:** increase sampling temperature and retry when no candidate passes. Repeated failures can trigger backtracking by removing the last accepted couplet.
7. **Poem ranking:** generate multiple complete poems when requested, rank them by model score and optionally rerank by style distance.

### Constraint classes

| Constraint | Purpose |
|---|---|
| Structural tokens | Enforce one hemistich separator and couplet termination in the expected order |
| Length and shape | Bound word counts and relative hemistich length |
| Lexicon | Restrict output to words represented in the poetry lexicon above the configured count |
| Rhyme and refrain | Check the final word against qafiye/radif conditions |
| Matla | Enforce the opening-couplet rhyme condition for supported forms |
| Masnavi pair rhyme | Require the selected couplet-ending pattern when pair mode is enabled |
| Repetition | Reject repeated words, phrases and excessive overlap with previous lines |
| Rhythm estimate | Keep estimated syllable counts within the configured tolerance |

These are explicit computational checks. They do not amount to a formal proof of poetic quality or exact classical meter.

## Style analysis

stylekit.py computes heuristic register features such as archaic function-word ratio, lexical rarity, rare-word share, type-token ratio, average hemistich length and rhyme-ending diversity. stylecheck.py compares generated samples with a baseline built from real poems for the selected poet/form.

The resulting distance is a descriptive heuristic. It is not a validated measure of literary quality and should not be interpreted as a definitive authorship or style-authenticity score.

## Telegram serving layer

The bot is an adapter around the command-line generator:

~~~mermaid
sequenceDiagram
    participant U as Telegram user
    participant B as bot.py
    participant C as core.py
    participant A as generate_fast.py
    participant P as poet.py
    U->>B: Generation request
    B->>C: Validate request / check credits
    C->>A: Build compatible CLI arguments
    A->>P: Translate to poet.py gen
    P-->>A: Generated output
    A-->>B: Progress and result
    B->>C: Parse/save/refund as needed
    B-->>U: Deliver poems
~~~

The bot validates input, checks and debits credits, launches the generator as a subprocess, streams progress and terminates the child on cancellation or timeout. Failed jobs can refund credits. The subprocess boundary isolates per-request model memory and cancellation, but model loading incurs startup overhead for each job.

core.py contains user/credit state and command construction. generate_fast.py preserves the bot's older command contract while translating supported arguments to the current CLI. The model can also be used without Telegram.

## Quick start

### Requirements

- Python 3.10+
- PyTorch build appropriate for the target CPU/CUDA environment
- NumPy and tokenizers
- Corpus archive or prepared data cache for training
- Optional Triton for supported CUDA kernel acceleration
- Optional Telegram bot token for bot serving

Install Python dependencies:

~~~bash
git clone https://github.com/alirezaseza/Persian-Poetry-Generation.git
cd Persian-Poetry-Generation

python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
~~~

### Validate the runtime

~~~bash
python -u poet.py selftest
~~~

### Generate poetry

~~~bash
python -u poet.py gen --poet حافظ --form غزلیات --n 3 --best-of 8
~~~

### Training

The main training command supports resumable staged training. A short smoke run is useful before a longer training budget:

~~~bash
python -u poet.py all --smoke
~~~

A longer run can be started with a wall-clock budget:

~~~bash
python -u poet.py all --hours 16
~~~

Training requires the project data layout and the Ganjoor archive or a valid parsed cache. See the CLI help for the current data and model-size options.

## Command-line interface

The primary entry point is poet.py. The main command families are:

| Command | Role |
|---|---|
| selftest | Validate model, text utilities and incremental KV-cache behavior |
| data | Prepare or inspect corpus data |
| all | Run the staged training pipeline |
| train | Run a selected training stage |
| gen | Generate constrained poetry |
| eval | Evaluate checkpoints and/or generation behavior |

For exact arguments available in the checked-out revision:

~~~bash
python poet.py --help
python poet.py gen --help
python poet.py all --help
~~~

The Telegram adapter calls the same generation implementation through generate_fast.py.

## Runtime dependencies

Core Python packages are listed in requirements.txt:

- torch
- numpy
- tokenizers
- huggingface_hub
- pyarrow
- zstandard
- matplotlib
- python-telegram-bot

Triton is optional. CUDA availability and kernel support depend on the installed PyTorch/Triton builds and the GPU driver stack.

## Limitations

- The syllable counter is heuristic; exact aruz scansion is not implemented.
- Rhyme detection and lexical constraints are algorithmic approximations of poetic structure.
- Style distance measures a small set of corpus statistics, not literary merit or authorship.
- Training trajectories depend on hardware, kernels, sampling and loader timing; wall-clock resume is not deterministic replay.
- The Telegram subprocess model trades memory isolation and cancellation boundaries for repeated model startup cost.
- Generated poems still require human editorial judgment.

## License and acknowledgements

See the repository license and the upstream dataset/source terms before redistributing corpus material or generated datasets. Users are responsible for respecting the licenses and usage conditions of source corpora.
