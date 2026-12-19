# PrestonGPT

A language model fine-tuned to write like me. I took Mistral-7B through the full alignment pipeline (SFT → reward model → RLHF with PPO) on my own writing, and serve it through a FastAPI backend.

## Pipeline

```
my writing ──► SFT (LoRA) ──► preference pairs ──► reward model ──► PPO (RLHF) ──► FastAPI
```

1. **Data.** I collected my own writing (essays, messages, notes), cleaned it, and split it into prompt/response pairs.
2. **SFT.** I fine-tuned Mistral-7B with LoRA adapters using Hugging Face `transformers` + `peft`, so it trains on a single GPU.
3. **Reward model.** I generated multiple responses per prompt, ranked them by how much they sound like me, and trained a reward model on the preference pairs.
4. **RLHF.** I optimized the SFT model against the reward model with PPO (TRL), using a KL penalty to keep it from drifting into reward hacking.
5. **Serving.** A FastAPI endpoint loads the merged model and returns completions.

## How LoRA works

### Why not full fine-tuning?

<!-- What does it cost to update all 7.25B weights? (weights + gradients + optimizer state, ~16 bytes/param → ~116 GB). Why doesn't that fit? -->

### The idea: learn a low-rank correction

<!-- A linear layer computes y = Wx. LoRA freezes W and learns ΔW = BA instead.
     Shapes: W is d_out × d_in, A is r × d_in, B is d_out × r.
     Write out: y = Wx + (BA)x · (alpha / r) -->

### Why low rank is enough

<!-- Your intuition for why the change fine-tuning needs (general model → your voice) can be captured by a small-rank update. What does r control? -->

### Parameter count

<!-- Work one example: a 4096 × 4096 attention projection at r = 8.
     Full ΔW = ? parameters. A + B = ? parameters. What fraction is that? -->

### Design choices

<!-- - Why B starts at zero (what does the model output at step 0?)
     - Why compute (x @ Aᵀ) @ Bᵀ instead of building BA
     - What alpha / r does
     - Which layers you put LoRA on, and why -->

## Results

| Model | Style match (judge) | Example |
|---|---|---|
| Mistral-7B base | — | — |
| + SFT (LoRA) | — | — |
| + RLHF (PPO) | — | — |

<!-- Fill in with your real numbers / a sample output -->

**Sample**
> **Prompt:** _your prompt here_
> **PrestonGPT:** _model output here_

## Stack

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · TRL (PPO) · FastAPI

## Run it

```bash
git clone https://github.com/yoshinop27/PrestonGPT
cd PrestonGPT
pip install -r requirements.txt

# serve
uvicorn app.main:app --reload
curl -X POST localhost:8000/generate -H "Content-Type: application/json" \
  -d '{"prompt": "Write a text to my coach about missing practice"}'
```

## Roadmap

- [ ] Preference-labeling app (React + FastAPI + PostgreSQL) with agreement checks on repeat comparisons
- [ ] Eval harness: held-out prompts, Claude as LLM judge scoring style match and quality per checkpoint
- [ ] W&B tracking for training runs and evals
- [ ] vLLM serving on Kubernetes
- [ ] Log requests and user feedback to PostgreSQL
