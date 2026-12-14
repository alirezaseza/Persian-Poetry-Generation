<div align="center">

# 📜 Persian Poetry Generation

**A Persian poetry language model built from scratch in PyTorch: data pipeline, training, constrained decoding and a Telegram bot.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Triton](https://img.shields.io/badge/kernels-Triton%20(optional)-76B900)
![Telegram](https://img.shields.io/badge/bot-Telegram-2CA5E0?logo=telegram&logoColor=white)

[About](#-about) · [Architecture](#-architecture) · [Training](#-training) · [Results](#-results) · [Usage](#-quick-start) · [فارسی](#-فارسی)

</div>

---

## 📖 About

Classical Persian poetry has hard structure: **qafiye** (rhyme), **radif** (refrain), paired hemistichs and syllable length. A generic language model rarely respects all of them. This project trains a compact decoder-only Transformer on Persian prose and poetry, then enforces structure at decoding time with constrained sampling and candidate ranking.

No pretrained model weights are used.

## 🏗 Architecture

```mermaid
flowchart LR
    T[Token + tied embedding] --> B
    subgraph B[Decoder block × N]
        direction TB
        R1[RMSNorm] --> A[Grouped-query attention<br/>RoPE + QK-Norm] --> R2[RMSNorm] --> F[SwiGLU]
    end
    B --> N[RMSNorm] --> H[Tied output head]
```

| Component | Choice |
|---|---|
| Attention | GQA, KV cache for incremental decoding |
| Positions | RoPE (θ = 10,000) |
| Normalization | RMSNorm, pre-norm, QK-Norm |
| Feed-forward | SwiGLU |
| Tokenizer | BPE, 16K vocabulary, special tokens for poet, form, rhyme and syllables |
| Context | 512 tokens |

### Model sizes

| Name | dim | Layers | Heads / KV | Parameters (approx.) |
|---|:---:|:---:|:---:|:---:|
| small | 512 | 10 | 8 / 4 | 38M |
| base | 640 | 12 | 10 / 5 | 65M |
| large | 768 | 12 | 12 / 6 | 90M |
| xl | 896 | 14 | 14 / 7 | 140M |
| xxl | 1024 | 16 | 16 / 8 | 200M |

`--size auto` benchmarks your GPU and picks the largest size that fits both memory and the time budget.

## 🏋 Training

```mermaid
flowchart LR
    P[Prose<br/>Wikisource · Wikipedia · naab] --> PT[Pretrain]
    G[Ganjoor poetry] --> FT[Finetune]
    PT --> FT --> ST[Style stage<br/>optional]
```

| Setting | Pretrain | Finetune |
|---|:---:|:---:|
| Peak learning rate | 6e-4 | 1.5e-4 |
| Warm-up steps | 300 | 100 |
| Dropout | 0.05 | 0.15 |
| Prose share | 85% | 15% |
| Early stopping | – | patience 5 |

- **Rhyme-weighted loss:** extra weight on the final tokens of each couplet
- **AdamW** (fused), gradient accumulation, **EMA** of weights
- bf16/fp16 mixed precision, automatic micro-batch tuning
- Atomic checkpoints with resume; `Ctrl+C` or a `STOP` file saves safely
- Triton kernels for RMSNorm, SwiGLU and cross-entropy, with PyTorch fallback

## 📈 Results

![Training curves](training_curves.png)

Validation perplexity on poems (EMA weights) falls from about **30.5** at the first plotted point to about **26** after finetuning. These numbers measure language modeling, not literary quality.

## 🎯 Constrained generation

1. Sample several candidate couplets (temperature + nucleus sampling)
2. Reject broken rhyme or radif, repetition and off-length lines
3. Restrict words to a lexicon built from the poetry corpus
4. Rank the survivors, optionally by closeness to a poet's style

## 🚀 Quick start

Requires an NVIDIA GPU with CUDA for training. Install the [PyTorch build](https://pytorch.org/get-started/locally/) for your system first.

```bash
git clone https://github.com/alirezaseza/Persian-Poetry-Generation.git
cd Persian-Poetry-Generation
pip install -r requirements.txt

python poet.py selftest              # sanity checks
python poet.py all --smoke           # tiny end-to-end run
python poet.py all --hours 16        # data + training
```

Data preparation needs a `ganjoor-data.tar.zst` archive next to `poet.py`. It is not part of this repository, and neither are the trained weights.

```bash
python poet.py gen --poet حافظ --form غزلیات
python poet.py gen --qafiye ان --radif ما
python poet.py gen --poet سعدی --n 3 --best-of 8
```

| Flag | Meaning |
|---|---|
| `--couplets` | Couplets per poem |
| `--temp`, `--top-p` | Sampling control |
| `--first` | Given opening hemistich |
| `--pair` | Rhyme both hemistichs (masnavi) |
| `--syl`, `--tol` | Syllable target and tolerance |
| `--style-weight` | Poet-style reranking |

`stylecheck.py` compares the style of generated poems with real poems of a poet.

## 🤖 Telegram bot

```bash
cp .env.example .env     # add your token and admin ID
python bot.py
```

Menus for poet and form, per-user credits, admin commands, one generation at a time with cancel, timeout and automatic refund.

## 📁 Project layout

```
├── poet.py           # data, model, training, generation CLI
├── poet_text.py      # Persian text processing and corpus loaders
├── ops.py            # Triton kernels + PyTorch fallbacks
├── stylekit.py       # style features
├── stylecheck.py     # style comparison tool
├── bot.py            # Telegram interface
├── core.py           # credits, logging, generator commands
├── texts.py          # bot messages
├── textutil.py       # input validation
└── generate_fast.py  # adapter between bot and poet.py
```

## ⚠️ Notes

- Check the licenses of the datasets before redistributing data or weights.
- Never commit `.env`, `bot_data/`, `logs/` or `poems/`: they contain secrets and user data.

---

## 🇮🇷 فارسی

مدل زبانی تولید شعر فارسی که از صفر ساخته شده است: آماده‌سازی داده، آموزش، تولید با رعایت قافیه و ردیف، و بات تلگرام.

ابتدا روی نثر فارسی پیش‌آموزش می‌بیند و سپس روی اشعار گنجور تنظیم می‌شود. وزن‌های آموزش‌دیده و داده‌ها در این مخزن نیستند.
