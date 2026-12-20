# Why Do People Dislike AI-Generated Images? Decomposing Perceptual Artifacts and Attribution-Driven Disappointment via Meta-Analytic Structural Equation Modeling and Large-Scale Open Preference Data

Replication package and submission archive for: **Koichi Yamane** (Independent Researcher, Japan; ORCID: 0009-0007-8227-5727). *Why Do People Dislike AI-Generated Images? Decomposing Perceptual Artifacts and Attribution-Driven Disappointment via Meta-Analytic Structural Equation Modeling and Large-Scale Open Preference Data* (2026).

> **日本語仮タイトル**：なぜ人はAI生成画像に失望するのか？―視覚的違和感と帰属バイアスを分解するメタ分析構造方程式モデリング（MASEM）および大規模公開データ統合解析―  
> **基本テンプレート**：[`netch-git/paper-template`](https://github.com/netch-git/paper-template)  
> **企画アーカイブ**：[`netch-git/paper-idea-archive`](https://github.com/netch-git/paper-idea-archive) (`ideas/002_ai-generated-image-aversion/`)

## Overview

This repository provides a reproducible research pipeline investigating **why people dislike or feel disappointed by AI-generated images**, without additional surveys or proprietary lab experiments, combining three complementary studies:

1. **Study 1 — Three-Level Meta-Analysis & MASEM (TSSEM)**: PRISMA 2020 systematic review (2017–2026), Hedges' *g* synthesis with cluster-robust variance estimation (CR2), and two-stage structural equation modeling (`metaSEM::tssem1`/`tssem2`) comparing competing top-down mediators (perceived effort, anthropocentric creativity/authenticity, narrativity/emotion).
2. **Study 2 — One-Stage IPD Re-Analysis of Open Experimental Data**: Crossed random-effects modeling (participants × stimuli × studies) on publicly shared OSF/Figshare microdata (e.g., Bellaiche et al., 2023; Grassini & Koivisto, 2024) to test viewer-trait × AI-label interactions.
3. **Study 3 — Bottom-Up Perceptual Artifact Decomposition**: Regression, nonlinear GAM, and Shapley (LMG) variance decomposition on large-scale open human preference datasets (**RichHF-18K**, **ImageRewardDB**) to quantify the relative impact of `artifact_score`, `misalignment_score`, and `aesthetics_score` on `overall_score`.

## Target Journals

- **Computers in Human Behavior** (Elsevier, SSCI Q1, CiteScore 22.6) — Hybrid (Subscription APC free / Gold OA est. USD 4,840)
- **Psychology of Aesthetics, Creativity, and the Arts** (APA, Q1, IF 3.0) — Hybrid (Subscription APC free / Gold OA est. USD 1,800–3,500; Registered Reports supported)
- **International Journal of Human-Computer Studies** (Elsevier, Q1–Q2, h-index 217) — Hybrid (Subscription APC free / Gold OA est. USD 3,000–3,510)

## Folder Layout

- Root files hold `GEMINI.md`, `.gitignore`, `CITATION.cff`, `LICENSE`, and `requirements.txt`.
- `config/` keeps YAML search rules, date bounds, pilot flags, and PICOS screening criteria outside code (`config/search_config.yaml`).
- `protocol/` stores the spun-out proposal specification (`protocol/proposal.md`) and future OSF/PRISMA-P preregistration drafts.
- `literature/` stores screening records and extracted effect sizes / correlation matrices while excluding copyrighted PDFs from Git.
- `data/` separates raw downloads (`data/raw/`) from processed analytic tables (`data/processed/`), ignored in Git and shared as frozen release snapshots.
- `src/`, `scripts/`, and `tests/` house numbered Python/R steps, metadata toggles, AI-style checks, and unit tests.
- `audited_outputs/` stores final 300 DPI figures and summary CSV tables read by `manuscript/` Quarto builds.

## Open Data Sources

- **RichHF-18K** (Google Research, CVPR 2024; 17,760 images): `https://github.com/google-research-datasets/richhf-18k` (paired images: `https://huggingface.co/datasets/yuvalkirstain/pickapic_v1`)
- **ImageRewardDB** (THUDM, NeurIPS 2023; ~137K expert comparisons): `https://huggingface.co/datasets/zai-org/ImageRewardDB` / `https://github.com/THUDM/ImageReward`
- **Bellaiche et al. (2023) OSF Dataset**: `https://osf.io/cgw8v/`
- **Pew Research Center American Trends Panel (auxiliary benchmark)**: `https://www.pewresearch.org/american-trends-panel-datasets/`

## Setup and Run Steps

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENALEX_API_KEY="your_token"
python3 -m unittest discover -s tests -v
```
