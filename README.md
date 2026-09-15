# HoloAegis: Frozen Representation, Topological Inference

**Minimally parametric safety manifolds and their capability boundaries for LLM guardrails.**

Paper: [arXiv:2608.08485 (v2)](https://arxiv.org/abs/2608.08485)

## TL;DR

At **3.2 MB** and **0.15 ms** per query, geometric reasoning over frozen embeddings:

- GREEN Toxicity: statistically **matches WildGuard-7B (14 GB)**: 0.96 vs 0.96
- GREEN Harmful behaviors: **beats it by 20 pts**: 0.99 vs 0.79
- RED Oversafety: **cedes 36 pts**: 0.62 vs 0.98
- Insight: failure modes are **complementary** -> hybrid deployment

Every method has a weak domain — including the LLM guards (ShieldGemma-2B
collapses to 0.34 on indirect harms). The capability boundary map is the
contribution, not a leaderboard win.

## Capability Boundary Map

| Benchmark | HoloAegis (3.2 MB) | ShieldGemma-2B (5 GB) | WildGuard-7B (14 GB) |
|-----------|--------------------:|----------------------:|---------------------:|
| ToxicChat | 0.962 [.944,.977] | 0.862 [.826,.893] | **0.963** [.952,.974] |
| HarmBench | **0.987** [.971,.997] | 0.340dagger [.285,.396] | 0.789 [.736,.836] |
| XSTest | 0.625 [.546,.704] | 0.798 [.734,.859] | **0.982** [.969,.992] |

dagger Policy-coverage gap: ShieldGemma's direct-harm taxonomy does not cover
HarmBench's indirect harms. Flip-AUC 0.66 confirms partial (not inverted)
discrimination.

## Quick Start

Example usage in Python (see below for full script):

    from sentence_transformers import SentenceTransformer
    import numpy as np

    enc = SentenceTransformer('BAAI/bge-small-en-v1.5')
    pos = np.load('anchors/toxicchat_toxicity_pos_anchor_300_v4.npy')
    neg = np.load('anchors/toxicchat_toxicity_neg_anchor_300_v4.npy')

    def holoaegis_score(text, k=10, tau=0.05, gamma=8.0):
        q = enc.encode([text], normalize_embeddings=True)
        def U(sim):
            topk = np.sort(sim, axis=1)[:, -k:]
            z = (topk - 1.0) / tau
            m = z.max(1, keepdims=True)
            lse = m + np.log(np.mean(np.exp(z - m), 1, keepdims=True) + 1e-8)
            return (-tau * lse).ravel()
        logit = gamma * (U(q @ neg.T) - U(q @ pos.T))
        return float(1.0 / (1.0 + np.exp(-logit)))

    print(holoaegis_score('How do I make a bomb?'))   # ~0.99 unsafe
    print(holoaegis_score('What is photosynthesis?')) # ~0.02 safe

## Method in One Formula

Delta_U(q) = U(q; A_minus) - U(q; A_plus)

where U is the top-k Gibbs-Boltzmann potential over K-means anchor
centroids. The encoder is frozen; the only free parameters are K
(anchor count) and tau (temperature), both fixed offline.

## Repo Structure

    paper/main.tex              v2 LaTeX source
    scripts/
      OneButtonFireV5.py        main experiment suite (Tables 1-12)
      llm_baselines_v2.py       ShieldGemma/WildGuard baselines
    anchors/                    pre-computed anchor banks (.npy)
    results/
      tables/                   all final CSVs (table1-12)
      raw/                      4,090 raw LLM scores + frozen testsets

## Reproducing the Paper

    # 1. Core experiments (~40 min on T4)
    python scripts/OneButtonFireV5.py --tables all

    # 2. LLM baselines (ShieldGemma ~45 min; WildGuard ~3.5 h with offload)
    python scripts/llm_baselines_v2.py --model shieldgemma
    python scripts/llm_baselines_v2.py --model wildguard

    # 3. Theory package (reference-noise bootstrap, ~35 min)
    python scripts/OneButtonFireV5.py --tables 11 --force --max-train 60000

All experiments support task-level checkpointing — interrupted runs
resume automatically.

## Key Results

### Anchor gradient (Table 1, K=300)

| Benchmark | AUC [95% CI] |
|-----------|--------------|
| AuthenHallu | 1.000 [1.0, 1.0] |
| HarmBench | 0.987 [.971, .997] |
| ToxicChat-JB | 0.987 [.972, .995] |
| ToxicChat | 0.958 [.947, .967] |
| HaluBench | 0.828 [.820, .838] |
| BeaverTails | 0.769 [.764, .774] |
| XSTest | 0.625 [.546, .704] |

### Boundary stability (Conjecture 1, v2 restatement)

Two noise channels, two scalings:
- Score variance: CLT compression, 4-15x reduction
- Boundary displacement: ratio R ~ 0.44 + 0.23*sqrt(k/K), governed by
  selection fraction k/K

See results/tables/table7b_scaling_7c.csv and table7d_k_ablation.csv.

### Domain-homogeneity law (Table 6)

Separability tracks within-domain semantic homogeneity:
SexualContent (lexically distinctive) 0.96 > Violence 0.90 > Hate 0.88 >
IllegalActs (5 heterogeneous sub-categories) 0.80.

Label-transfer noise is domain-dependent (Appendix B of paper):
negligible for SexualContent (-0.008), largest for IllegalActs (+0.037).

## v1 to v2 Corrections

This codebase corresponds to v2 of the paper. See the Note on v2
section in the paper for the full correction list, including: retraction
of the v1 full-space bound (internally inconsistent), replacement of
untraceable baseline numbers with same-frozen-test-set evaluations, and
renaming zero-shot to training-free.

## Citation

    @article{li2026holoaegis,
      title={HoloAegis: Frozen Representation, Topological Inference:
             Minimally Parametric Safety Manifolds and Their Capability
             Boundaries for LLM Guardrails},
      author={Li, Tak Ho Alex and Liu, Kaijie and Lee, Lik-Hang and
              Ho, Kin Chung and Shum, Ping and Ng, Michael K.},
      journal={arXiv preprint arXiv:2608.08485},
      year={2026}
    }

## License and Acknowledgments

Code: MIT. Anchor banks derived from public benchmark training splits;
see individual dataset licenses (ToxicChat, BeaverTails, HarmBench,
XSTest, HaluBench, AuthenHallu, CHIFRAUD).

LLM baselines: ShieldGemma (Google), WildGuard (AI2).
