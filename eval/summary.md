# GlossVis: Evaluation Summary
**Benchmark:** 12 scientific papers · 7 ML/AI domains · 6 LLM backends

---

## Corpus

| Document | Domain | Citation Format |
|----------|--------|-----------------|
| BERT | NLP | `AUTHOR_YEAR` |
| Transformer | NLP | `NUMERIC_BRACKET` |
| Faster R-CNN | Computer Vision | `NUMERIC_BRACKET` |
| ResNet | Computer Vision | `NUMERIC_BRACKET` |
| U-Net | Medical Imaging | `NUM_DOT` |
| ViT | Computer Vision | `AUTHOR_YEAR` |
| Swin Transformer | Computer Vision | `NUMERIC_BRACKET` |
| EfficientNet | Computer Vision | `AUTHOR_YEAR` |
| GCN | Graph Learning | `AUTHOR_YEAR` |
| DDPM | Generative Models | `NUMERIC_BRACKET` |
| PPO | Reinforcement Learning | `ALPHA_KEY` |
| TSGAN | Time-Series | `AUTHOR_YEAR` |

---

## Pipeline Performance (gemma3:4b)

| Task | Token F1 | Exact Match | Phase 1 Share | Phase 2 Share |
|------|----------|-------------|---------------|---------------|
| Citations | 0.8327 | 0.7371 (title) / 0.9164 (year) | 100% | 0% |
| Abbreviations | 0.6633 | 0.4654 | 38.3% (36 items) | 61.7% (58 items) |
| Symbols | 0.3692 | 0.1286 | 23.0% (17 items) | 77.0% (57 items) |

> Citations are fully resolved by the deterministic Phase 1 (regex). Abbreviations and symbols rely primarily on Phase 2 (RAG/SLM), with an ILV post-filter applied to abbreviations to suppress hallucinations.


---

## Multi-Model Comparison

![Multi-Model Robustness](tables/table_D_multimodel_robustness.png)

> Best accuracy–latency tradeoff: **4–7B models**. The 1.5B model underperforms on symbol resolution; the 14B model yields minimal gains at ~55% increased latency.


---

## Key Findings

| Claim | Evidence |
|-------|----------|
| Dual-phase architecture is effective | Phase 1 handles 100% of citations; Phase 2 resolves 62–77% of ambiguous terms |
| Generalization across domains | Stable metrics across 7 domains and 4 citation formats |
| Locally deployable | Full annotation completes in ~13–29s per paper without cloud GPU |
| Optimal model size: 4–7B | Near-parity with 14B at ≤60% of inference time |