# Usage & Command Reference

CLI command formats and examples for tokenizer training, dataset sharding, model pre-training, and interactive generation. Run any module with `--help` for the full list of flags.

---

## 1. Train Custom BPE Tokenizer

Streams text from one or more Hugging Face datasets and saves a Byte-Level BPE tokenizer to `tokenizer/`.

- `--source` format: `dataset:subset:text_column:max_chars` (leave `subset` empty if none; repeatable).

```bash
uv run python -m llm_forge.data.train_tokenizer \
  --source HuggingFaceFW/fineweb-edu:sample-10BT:text:750000000 \
  --source bigcode/the-stack-smol:data/python:content:70000000 \
  --source bigcode/the-stack-smol:data/javascript:content:40000000 \
  --source bigcode/the-stack-smol:data/typescript:content:40000000 \
  --source bigcode/the-stack-smol:data/c++:content:30000000 \
  --source bigcode/the-stack-smol:data/shell:content:25000000 \
  --source bigcode/the-stack-smol:data/sql:content:20000000 \
  --source bigcode/the-stack-smol:data/markdown:content:25000000 \
  --vocab-size 50304 \
  --out-dir tokenizer
```

---

## 2. Prepare Tokenized Dataset Shards

Streams, tokenizes, and writes `uint16` `.bin` shards into `<out-dir>/{train,val}/`.

### FineWeb-Edu (1B tokens)

```bash
uv run python -m llm_forge.data.prepare \
  --dataset HuggingFaceFW/fineweb-edu \
  --subset sample-10BT \
  --tokenizer tokenizer \
  --out-dir data/fineweb_edu \
  --shard-size 100000000 \
  --val-tokens 10000000 \
  --max-tokens 1000000000
```

### Cosmopedia-v2 (300M tokens)

```bash
uv run python -m llm_forge.data.prepare \
  --dataset HuggingFaceTB/smollm-corpus \
  --subset cosmopedia-v2 \
  --text-column text \
  --tokenizer tokenizer \
  --out-dir data/cosmopedia_v2 \
  --shard-size 100000000 \
  --val-tokens 10000000 \
  --max-tokens 300000000
```

### The Stack Smol — Python (150M cap)

```bash
uv run python -m llm_forge.data.prepare \
  --dataset bigcode/the-stack-smol \
  --subset data/python \
  --text-column content \
  --tokenizer tokenizer \
  --out-dir data/stack_python \
  --shard-size 100000000 \
  --val-tokens 5000000 \
  --max-tokens 150000000
```

### FineMath 4+ (100M tokens)

```bash
uv run python -m llm_forge.data.prepare \
  --dataset HuggingFaceTB/finemath \
  --subset finemath-4plus \
  --text-column text \
  --tokenizer tokenizer \
  --out-dir data/finemath \
  --shard-size 100000000 \
  --val-tokens 5000000 \
  --max-tokens 100000000
```

---

## 3. Train a Model

Experiment settings live in `configs/*.yaml`. Optional flags: `--run-name`, `--data-dir`, `--resume`, `--no-wandb`.

### Quick local smoke test

```bash
uv run python -m llm_forge.trainer.train \
  --config configs/gpt_test.yaml \
  --out-dir checkpoints/test \
  --no-wandb
```

### GPT-2 64M

```bash
uv run python -m llm_forge.trainer.train \
  --config configs/gpt2_64m.yaml \
  --out-dir checkpoints/gpt2_64m \
  --run-name gpt2-64m
```

### Resume an interrupted run

```bash
uv run python -m llm_forge.trainer.train \
  --config configs/gpt2_64m.yaml \
  --out-dir checkpoints/gpt2_64m \
  --resume
```

---

## 4. Generate Text (Interactive)

Loads a checkpoint and starts a streaming interactive prompt loop (press Enter on an empty line to exit).

```bash
uv run python -m llm_forge.generate \
  --checkpoint checkpoints/test/ckpt_best.pt \
  --tokenizer tokenizer \
  --max-tokens 200 \
  --temperature 0.8
```
