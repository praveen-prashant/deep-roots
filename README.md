# deep-roots — A 33-Day Deep Learning Journey from First Principles

A structured 33-day curriculum to build the hands-on skills required for a production ML engineering role. Everything is implemented from scratch where it matters, and with real tools where it counts.

**Start date:** April 4, 2026 &nbsp;|&nbsp; **Pace:** ~2.5 hrs/day &nbsp;|&nbsp; **Hardware:** Colab / Kaggle (free tier)

---

## Target Competencies

| # | Competency | Covered |
|---|---|---|
| 1 | Pre-train a model from scratch | Week 2–3 — 25M param GPT on TinyStories |
| 2 | Post-train end-to-end (data curation → SFT → RL) | Week 3–4 — curate, SFT, DPO |
| 3 | PyTorch fundamentals (autograd, custom ops) | Week 1 |
| 4 | CUDA / GPU kernels | Week 2 (Triton) + Day 30 |
| 5 | Code a deep learning model from scratch | Week 1 — GPT transformer, raw tensors |
| 6 | HuggingFace Transformers ecosystem | Week 3 Days 15–17 — API, datasets, PEFT, Accelerate |

---

## Structure

```
week1/   PyTorch fundamentals + GPT from scratch
week2/   CUDA kernels (Triton) + pre-training infrastructure + launch run
week3/   HuggingFace Transformers + pre-training analysis + SFT
week4/   RL post-training (DPO) + CUDA advanced + integration
```

Each day folder contains a `notes.md` with objectives, what was built, key learnings, and links to notebooks/code.

---

## Week 1 — PyTorch & Architecture from Scratch

| Day | Topic | Deliverable | Status |
|-----|-------|-------------|--------|
| [01](week1/day01-autograd/) | Tensors & Autograd Internals | micrograd-style autograd engine | ✅ |
| [02](week1/day02-custom-autograd-functions/) | Custom Autograd Functions | 3 custom Functions with gradcheck | ✅ |
| [03](week1/day03-mlp-from-scratch/) | MLP from Raw Tensors | MLP + Adam from scratch, trained | ⬜ |
| [04](week1/day04-attention-mechanism/) | Multi-Head Attention from Scratch | MHA class, causal mask, tested | ⬜ |
| [05](week1/day05-gpt-transformer/) | Full GPT Transformer from Scratch | Complete GPT class ~200 lines | ⬜ |
| [06](week1/day06-training-infrastructure/) | Training Infrastructure | Trainer: AMP, grad clip, scheduler, ckpt | ⬜ |
| [07](week1/day07-character-lm/) | Week 1 Project — Character-Level LM | Char GPT trained on Shakespeare | ⬜ |

## Week 2 — CUDA Kernels & Pre-training

| Day | Topic | Deliverable | Status |
|-----|-------|-------------|--------|
| [08](week2/day08-cuda-programming-model/) | CUDA Programming Model | Memory hierarchy diagram + summary | ⬜ |
| [09](week2/day09-triton-kernels/) | First Kernels with Triton | softmax, layernorm, matmul kernels | ⬜ |
| [10](week2/day10-flash-attention-kernel/) | FlashAttention Kernel | Triton fused attention + benchmark | ⬜ |
| [11](week2/day11-data-curation-pipeline/) | Data Curation Pipeline | filter → dedup → tokenize → .bin shards | ⬜ |
| [12](week2/day12-pretraining-dataloader/) | Efficient Pre-training DataLoader | Streaming DataLoader >5k tok/sec | ⬜ |
| [13](week2/day13-logging-checkpointing/) | Logging & Checkpointing | W&B logging; checkpoint resume works | ⬜ |
| [14](week2/day14-pretraining-run/) | Launch Pre-training Run | Pre-trained checkpoint + training curve | ⬜ |

## Week 3 — HF Transformers + Pre-training Analysis + SFT

| Day | Topic | Deliverable | Status |
|-----|-------|-------------|--------|
| [15](week3/day15-hf-core-api/) | HF Core API — Models, Tokenizers & Pipelines | Inference across 3 model families | ⬜ |
| [16](week3/day16-hf-datasets-peft-lora/) | HF Datasets + PEFT / LoRA | LoRA fine-tune; 90%+ param reduction | ⬜ |
| [17](week3/day17-hf-accelerate-trainer/) | HF Accelerate & Trainer API | Accelerate script on 2×T4 | ⬜ |
| [18](week3/day18-evaluate-pretrained-model/) | Evaluate Pre-trained Model | Perplexity, attention viz, PCA | ⬜ |
| [19](week3/day19-scaling-laws-chinchilla/) | Scaling Laws & Chinchilla | Compute-optimal analysis of your run | ⬜ |
| [20](week3/day20-posttraining-theory/) | Post-training Theory | Written SFT→RM→PPO explanation | ⬜ |
| [21](week3/day21-sft-data-curation/) | SFT Data Curation | 500–1k examples, ChatML, documented | ⬜ |
| [22](week3/day22-sft-training-loop/) | SFT Training Loop from Scratch | Custom loop with correct loss masking | ⬜ |
| [23](week3/day23-sft-experiment/) | Run SFT Experiment | SFT checkpoint + before/after comparison | ⬜ |
| [24](week3/day24-sft-evaluation/) | SFT Evaluation & Failure Modes | 10-prompt evaluation report | ⬜ |

## Week 4 — RL Post-training & Integration

| Day | Topic | Deliverable | Status |
|-----|-------|-------------|--------|
| [25](week4/day25-rlhf-theory/) | RLHF Theory & PPO for LLMs | Annotated RLHF pipeline diagram | ⬜ |
| [26](week4/day26-dpo-implementation/) | DPO — Theory & Loss from Scratch | DPO loss; unit-tested vs TRL | ⬜ |
| [27](week4/day27-reward-model/) | Reward Model from Scratch | RM with >75% acc on held-out pairs | ⬜ |
| [28](week4/day28-dpo-training-run/) | DPO Training Run | DPO checkpoint + reward margin log | ⬜ |
| [29](week4/day29-evaluate-rl-model/) | Evaluate RL-tuned Model | SFT vs DPO comparison report | ⬜ |
| [30](week4/day30-cuda-attention-kernel/) | Custom Attention Kernel — Benchmark | Triton kernel >50% FLOPS utilization | ⬜ |
| [31](week4/day31-pipeline-documentation/) | End-to-End Pipeline Documentation | README covering full pipeline | ⬜ |
| [32](week4/day32-interview-prep/) | Interview Prep — Technical Deep-Dives | 20 deep Q&A written answers | ⬜ |
| [33](week4/day33-portfolio-polish/) | Final Review & Portfolio Polish | Public-ready portfolio | ⬜ |

---

## Key Resources

| Area | Resource |
|------|----------|
| Autograd | [micrograd](https://github.com/karpathy/micrograd) — Karpathy |
| Architecture | [nanoGPT](https://github.com/karpathy/nanoGPT) — Karpathy |
| Pre-training | [llm.c](https://github.com/karpathy/llm.c) — Karpathy |
| CUDA / Triton | [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/) |
| FlashAttention | [arxiv 2205.14135](https://arxiv.org/abs/2205.14135) |
| Data curation | [FineWeb paper](https://huggingface.co/papers/2306.01116) |
| Scaling laws | [Chinchilla](https://arxiv.org/abs/2203.15556) |
| SFT quality | [LIMA](https://arxiv.org/abs/2305.11206) |
| RLHF pipeline | [InstructGPT](https://arxiv.org/abs/2203.02155) |
| DPO | [Rafailov et al. 2023](https://arxiv.org/abs/2305.18290) |
| HF ecosystem | [Transformers](https://huggingface.co/docs/transformers) · [PEFT](https://github.com/huggingface/peft) · [TRL](https://github.com/huggingface/trl) |

---

## Progress Tracking

Update the ⬜ to ✅ in the tables above as you complete each day. Each day folder has a `notes.md` — fill it in as you go, it becomes your portfolio evidence.

> "The best way to understand a system is to build it twice — once wrong, once right."
