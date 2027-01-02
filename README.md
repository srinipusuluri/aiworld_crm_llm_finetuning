# CRM Fine-Tune Studio

Supervised fine-tuning of a small language model on CRM tasks, compared with few-shot prompting, using LoRA and QLoRA, running entirely on an Apple Silicon Mac using [MLX-LM](https://github.com/ml-explore/mlx-lm).

- **Base model:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Fine-tuned model (QLoRA, merged):** [srpusuluri/qwen2.5-1.5b-crm-qlora-mlx](https://huggingface.co/srpusuluri/qwen2.5-1.5b-crm-qlora-mlx)
- **Tasks:** lead scoring, support case triage, call notes to CRM activity records
- **Data:** fully synthetic. All companies, people and business rules are invented.
- **Tested on:** Apple M4, 16 GB unified memory

**Paper:** [paper/crm_finetuning.pdf](paper/crm_finetuning.pdf). The answers behind the results are in `results/final_*.json`.

## How I fine-tuned the base model

Run the [Quick start](#quick-start) install first to repeat these steps.

I did not train a model from scratch. I started from Qwen2.5-1.5B-Instruct and taught it three CRM tasks on an Apple M4 with 16 GB, using MLX-LM.

### 1. Make the training data
`make_data.py` writes chat examples (instruction, CRM input, ideal reply) using invented house rules: 1200 for training, 150 for validation and 150 for testing. The test set uses wording that never appears in training.

```bash
.venv/bin/python make_data.py
```

### 2. Make a 4-bit copy of the base model (for QLoRA)

```bash
.venv/bin/mlx_lm.convert --hf-path Qwen/Qwen2.5-1.5B-Instruct --mlx-path models/qwen-4bit -q --q-bits 4
```

The copy is about 0.87 GB, against about 3.1 GB for the original.

### 3. Train LoRA on the 16-bit model

```bash
.venv/bin/mlx_lm.lora --train -c lora_config.yaml \
  --model Qwen/Qwen2.5-1.5B-Instruct --data data --adapter-path adapters/lora
```

### 4. Train QLoRA on the 4-bit model
The settings are the same. Only the base model changes.

```bash
.venv/bin/mlx_lm.lora --train -c lora_config.yaml \
  --model models/qwen-4bit --data data --adapter-path adapters/qlora
```

### What happens during training
1. The model reads a batch of 4 examples.
2. It predicts each token of the ideal reply.
3. The loss measures the error on the reply only.
4. Only the small adapter weights are updated. The base model stays frozen.
5. This repeats for 600 iterations, and a checkpoint is saved every 200.

Validation loss fell from 3.89 to 0.002 (LoRA) and from 4.06 to 0.004 (QLoRA).

### 5. Use the fine-tuned model
The adapter (about 21 MB) is loaded on top of the unchanged base model:

```bash
.venv/bin/mlx_lm.generate --model Qwen/Qwen2.5-1.5B-Instruct --adapter-path adapters/lora \
  --system-prompt "You are the CRM assistant. Triage the support case. Reply with JSON only." \
  --prompt "Enterprise customer Orchid Capital: we wait minutes for pages to load. One team is blocked."
```

`./run.sh train` runs steps 1 to 4 in one go.

## Screenshots

The same input sent to the base model, few-shot prompting, LoRA and QLoRA.

### Lead scoring
![Lead scoring comparison](docs/images/lead-scoring.png)

### Case triage
![Case triage comparison](docs/images/case-triage.png)

### Call notes
![Call notes comparison](docs/images/call-notes.png)

This case shows a real miss. The input says "cost", which is wording held out from training. Few-shot and LoRA answered `RISK: COST` instead of the required `PRICE`; QLoRA was correct. One example does not show that QLoRA is better.

## Restrictions

- **Apple Silicon only.** Training, the UI and the fine-tuned models use MLX. They need a Mac with an M1 chip or later, and have been tested only on an Apple M4 with 16 GB.
- The QLoRA model is in MLX 4-bit format. It does not load in `transformers`.
- Demonstration only: the data and business rules are invented. Do not use it for real CRM decisions.

The merged QLoRA model is on Hugging Face: [srpusuluri/qwen2.5-1.5b-crm-qlora-mlx](https://huggingface.co/srpusuluri/qwen2.5-1.5b-crm-qlora-mlx). It scored 318 of 360; the unmerged adapter reported below scored 311.

## Quick start

Requires Apple Silicon, Python 3.11 and [uv](https://docs.astral.sh/uv/). The first run downloads the base model (about 3 GB).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

./run.sh train                 # generate data, train LoRA and QLoRA
.venv/bin/python app.py        # comparison UI at http://127.0.0.1:8766
.venv/bin/python score_all.py  # score all configurations (slow)
```

## How it works

### SFT (supervised fine-tuning)

Each training example is a conversation: an instruction, a CRM input and the ideal reply. The model predicts the reply one token at a time, and the loss measures how much probability it gave to each correct token. With `mask_prompt: true`, only the reply counts towards the loss. Gradient descent then adjusts the weights so the ideal reply becomes more likely.

SFT changes weights; here LoRA or QLoRA change a small add-on. For comparison, the UI and scorer also run **few-shot prompting**: the original model with 6 training examples in its prompt and no training.

SFT teaches a model a format and a behaviour. Here, that means fixed JSON fields and house rules such as "team blocked + Enterprise = P2".

### LoRA (low-rank adaptation)

Full fine-tuning updates every weight. LoRA freezes them and adds two small matrices, A and B, beside selected linear layers:

```
output = W·x  +  scale · B·A·x
         frozen   trained
```

The rank is the inner size of A and B (8 here). This run trains 5.3M parameters, 0.34% of the model, and saves an adapter of about 21 MB.

### QLoRA (quantized LoRA)

QLoRA is LoRA on top of a base model whose frozen weights are stored in 4 bits. The small adapter matrices stay in higher precision. Memory drops, at some risk to quality.

This project uses MLX's 4-bit quantization, not the NF4 format of the original QLoRA paper, so treat it as "QLoRA-style".

### Settings

| Setting | Value |
|---|---|
| Layers adapted | top 16 of 28 |
| Rank / scale | 8 / 20 |
| Iterations × batch size | 600 × 4 (about 2 epochs) |
| Learning rate | 1e-4 |
| Train / validation / test | 1200 / 150 / 150 |

## Training results

| | LoRA | QLoRA |
|---|---|---|
| Training time | 10.5 min | 11.8 min |
| Peak process memory | 5.9 GB | 3.9 GB |
| Final validation loss | 0.002 | 0.004 |

One run each, on a machine that was also serving the UI, so timings are approximate.

## Evaluation

Seven configurations are scored with the same code: the untuned model, the untuned model with the house rules, and the fine-tuned model, each at 16-bit and 4-bit, plus 6-shot prompting at 16-bit only. The plain base model is never told the required fields or labels, so its 0% is expected. The rules and few-shot prompts are the fairer baselines.

| Suite | Cases | What it tests |
|---|---|---|
| test | 150 | Held-out phrasings |
| standard | 60 | Training phrasings in new combinations |
| paraphrase | 60 | Wording absent from training and test |
| distractor | 60 | One irrelevant sentence added before and after |
| freeform | 30 | Hand-written, messy notes |

<!-- RESULTS -->
Share of cases with every field correct.

| Configuration | test | standard | paraphrase | distractor | freeform | all 360 |
|---|---|---|---|---|---|---|
| Base (16-bit) | 0/150 | 0/60 | 0/60 | 0/60 | 0/30 | 0 (0%) |
| Base + rules in prompt | 25/150 | 16/60 | 12/60 | 16/60 | 7/30 | 76 (21%) |
| Few-shot, 6 examples | 42/150 | 33/60 | 19/60 | 20/60 | 3/30 | 117 (32%) |
| **LoRA** | 135/150 | 60/60 | 47/60 | 59/60 | 19/30 | 320 (89%) |
| Base (4-bit) | 0/150 | 0/60 | 0/60 | 0/60 | 0/30 | 0 (0%) |
| Base 4-bit + rules | 19/150 | 11/60 | 7/60 | 12/60 | 4/30 | 53 (15%) |
| **QLoRA** | 130/150 | 59/60 | 46/60 | 54/60 | 22/30 | 311 (86%) |

What this shows, on this synthetic data:

- LoRA (89%) and QLoRA (86%) were far ahead of the base model with the rules in its prompt (21%) and of 6-shot prompting (32.5%).
- **The few-shot result is a weak baseline.** It used the first 6 training examples per task, unselected. They include no Hot lead, login case or P4 priority, and few-shot got 0 of 80 cases needing those labels. Balanced examples would probably do better.
- The rules prompt is also weak: its format example is a Cold lead, and the model answered Cold for 119 of 120 leads.
- The gap between LoRA and QLoRA is small and comes from one run each.
- Both drop on paraphrased and hand-written inputs, mostly on lead scoring in the paraphrase suite.
- LoRA answered `COST` instead of `PRICE` in 14 of its 40 misses, 13 of them on one repeated test phrase, "cost is a sticking point".
![Benchmark scoreboard for all seven configurations](docs/images/scoreboard.png)
<!-- /RESULTS -->

## Files

| File | Purpose |
|---|---|
| `make_data.py` | Synthetic training, validation and test data |
| `make_bench.py` | Four-suite CRM benchmark |
| `rules.py` | House rules as prompt text, for the prompted baseline |
| `lora_config.yaml` | Training settings |
| `run.sh` | End-to-end pipeline |
| `score_all.py` | Scoring for all configurations |
| `app.py`, `index.html` | Before/after comparison UI |
| `results/summary.json` | Scores for all configurations |
| `explain.html` | Plain-language explanation, served at `/explain` |

## Limitations

- The data is synthetic and the benchmark was written by the same author as the training data. The scores say nothing about performance on real CRM data.
- The rules are invented. For example, a lead can be "Hot" without a stated need.
- One training seed per method, so small differences between LoRA and QLoRA are not meaningful.
- Not suitable for production use.

## Licence

The base model is released under Apache 2.0.
