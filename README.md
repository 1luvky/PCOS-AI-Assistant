# PCOS Detection System — Diagnostic AI Pipeline

An end-to-end PCOS detection system combining **Corrective RAG (CRAG)** for lab report analysis with **trained deep learning models** for clinical data and ultrasound classification. Built on real hospital data with clinical-grade evaluation metrics.

---

## System Overview

```
                        PCOS Detection System
                               │
          ┌────────────────────┼────────────────────┐
          │                    │                    │
    PCOS Bot               Tabular MLP          Image CNN
  (CRAG Pipeline)        (Clinical Data)      (Ultrasound)
  Lab report analysis    541 patients          1468 scans
  LangGraph + Gemini     41 biomarkers         ResNet18
  Rule-based flags       ROC-AUC 0.9468        ROC-AUC 0.9541
```

---

## Trained ML Models — Results

### Model 1 — Clinical Tabular MLP
> **Colab Notebook:** [Open in Colab](https://colab.research.google.com/drive/1PVqy7EpJrK35XT2RTjvr-wAcbYqpas8K?usp=sharing)

Trained on the [Polycystic Ovary Syndrome (PCOS) Dataset](https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos) — 541 real patients across 10 Indian hospitals, 41 clinical biomarkers.

**Architecture**
```
Input (41 features)
  → Linear(41 → 128) + BatchNorm + ReLU + Dropout(0.3)
  → Linear(128 → 64) + BatchNorm + ReLU + Dropout(0.3)
  → Linear(64 → 1) + BCEWithLogitsLoss
```

**Key engineering decisions**
- `pos_weight = n_neg/n_pos = 2.05` — penalises PCOS misses 2× harder, directly improving sensitivity
- Stratified 70/15/15 train/val/test split to preserve 32.7% PCOS+ ratio across all sets
- `StandardScaler` fitted on train only, applied to val/test — prevents data leakage
- Early stopping (`patience=8`) on val loss — stopped at epoch 50, best checkpoint at epoch 42
- `ReduceLROnPlateau` scheduler: `3e-4 → 1.5e-4` triggered at plateau

**Test Set Results** (82 patients, never seen during training)

| Metric | Score |
|--------|-------|
| ROC-AUC | **0.9468** |
| Accuracy | **91%** |
| Sensitivity (PCOS recall) | **96.3%** |
| Specificity (No-PCOS recall) | **89.1%** |
| PCOS Precision | 0.81 |
| PCOS F1 | 0.88 |

> Sensitivity of **96.3%** means the model correctly identifies 26 out of 27 real PCOS cases in the test set — missing only 1.

**Classification Report**
```
              precision    recall  f1-score   support
     No PCOS       0.98      0.89      0.93        55
        PCOS       0.81      0.96      0.88        27
    accuracy                           0.91        82
```

---

### Model 2 — Ultrasound Image CNN (ResNet18)
> **Colab Notebook:** [Open in Colab](https://colab.research.google.com/drive/1PVqy7EpJrK35XT2RTjvr-wAcbYpas8K?usp=sharing)

Fine-tuned ResNet18 on 1468 labeled ultrasound images — hospital-labeled CSV with `Visible/Not-visible` polycystic ovary annotations.

**Architecture**
```
ResNet18 (ImageNet pretrained, 11.3M params)
  → Phase 1 (epochs 1–4):  Backbone frozen, head-only training
  → Phase 2 (epochs 5–30): Full fine-tuning at LR/5
  → Custom head: Linear(512→256) + BN + ReLU + Dropout(0.4) + Linear(256→1)
```

**Key engineering decisions**
- Two-phase training: frozen backbone → gradual unfreeze prevents destroying pretrained features
- `WeightedRandomSampler` balances 545 infected vs 799 not-infected per batch
- `pos_weight = 1.674` in loss as second-layer imbalance defence
- Dataset deduplicated by MD5 hash — found and removed 1922 cross-contaminated images between original train/test folders (99.5% overlap), rebuilt clean 70/15/15 split
- Augmentation: `RandomHorizontalFlip + RandomVerticalFlip + RandomRotation(15°) + ColorJitter` — medically valid for ultrasound orientation variance

**Test Set Results** (221 images, deduplicated holdout)

| Metric | Score |
|--------|-------|
| ROC-AUC | **0.9541** |
| Accuracy | **92%** |
| Sensitivity (PCOS recall) | **99%** |
| Specificity (No-PCOS recall) | **88%** |
| PCOS Precision | 0.83 |
| PCOS F1 | 0.90 |

**Classification Report**
```
                     precision  recall  f1-score  support
Not-visible (PCOS-)     0.99    0.88      0.93      138
    Visible (PCOS+)     0.83    0.99      0.90       83
           accuracy                       0.92      221
```

---

### Final Model Comparison

| Metric | Tabular MLP | Image CNN |
|--------|-------------|-----------|
| ROC-AUC | 0.9468 | **0.9541** |
| Accuracy | 91% | **92%** |
| Sensitivity | **96.3%** | 99%* |
| Specificity | **89.1%** | 88% |
| PCOS F1 | 0.88 | **0.90** |
| Dataset | 541 clinical rows | 1468 ultrasound scans |
| Training time | ~50 epochs, T4 GPU | ~30 epochs, T4 GPU |

> *Image CNN sensitivity is very high — note the ultrasound dataset is internet-sourced with hospital-provided labels. The tabular MLP is trained on verified clinical records from 10 hospitals and is the primary validated component.

---

## PCOS Bot — CRAG Diagnostic Pipeline

AI-powered PCOS lab report analyser using **Corrective RAG (CRAG)** as a **LangGraph StateGraph**, powered by **Gemini API**. No ML model — pure rule-based diagnostics grounded in the 2023 PCOS guideline.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set Gemini API key
cp .env.example .env   # add your GEMINI_API_KEY

# 3. Ingest knowledge base
python3 -m src.ingestion.run_ingest

# 4. Start the API
uvicorn src.api.main:app --reload --port 8000
```

Analyse a report:
```bash
curl -X POST http://localhost:8000/analyze-report \
  -H "Content-Type: application/json" \
  -d '{"report_text": "LH: 12.4 mIU/mL, FSH: 5.1 mIU/mL, Testosterone: 85 ng/dL, AMH: 7.2 ng/mL", "patient_context": "27F, irregular periods"}'
```

Interactive docs: **http://localhost:8000/docs**

---

## Project Structure

```
PCOS_Bot/
├── config/
│   └── settings.py                  # All config, loaded from .env
│
├── knowledge_base/
│   ├── guidelines/                  # 3 PDFs — 2023 PCOS guideline
│   ├── research_papers/             # 9 research paper PDFs
│   ├── patient_education/           # 5 patient education TXTs
│   └── handcrafted_knowledge/       # Add custom documents here
│
├── src/
│   ├── state/
│   │   ├── crag_state.py            # TypedDict: CRAGState
│   │   └── analysis_state.py        # TypedDict: AnalysisState
│   │
│   ├── nodes/                       # One function per graph node
│   │   ├── retrieve.py              # CRAG Step 1 — ChromaDB retrieval
│   │   ├── grade.py                 # CRAG Step 2 — Gemini Flash grading
│   │   ├── rewrite.py               # CRAG Step 3 — Gemini query rewrite
│   │   ├── refine.py                # CRAG Step 4 — chunk filtering
│   │   ├── assemble.py              # CRAG Step 5 — dedup + rank + cite
│   │   ├── parse_report.py          # Analysis Node 1 — regex parser + reference ranges
│   │   ├── flag_indicators.py       # Analysis Node 2 — rule-based PCOS flags
│   │   └── generate_narrative.py    # Analysis Node 3 — Gemini Pro narrative
│   │
│   ├── graphs/
│   │   ├── crag_graph.py            # LangGraph StateGraph (CRAG, 5 nodes)
│   │   └── analysis_graph.py        # LangGraph StateGraph (Analysis, 4 nodes)
│   │
│   ├── ingestion/
│   │   ├── loader.py                # PDF + TXT loader with tier tagging
│   │   ├── chunker.py               # RecursiveCharacterTextSplitter
│   │   ├── embedder.py              # text-embedding-004 singleton
│   │   ├── vector_store.py          # ChromaDB persistent store
│   │   └── run_ingest.py            # CLI: python3 -m src.ingestion.run_ingest
│   │
│   └── api/
│       ├── main.py                  # FastAPI app (lifespan warm-up)
│       └── routes/analyze.py        # POST /analyze-report
│
├── ml_models/
│   ├── pcos_mlp_fixed.py            # Tabular MLP — clinical biomarkers
│   ├── pcos_image_cnn.py            # ResNet18 CNN — ultrasound classification
│   └── pcos_catboost.py             # CatBoost — tree-based baseline
│
├── tests/
│   ├── test_nodes.py                # 19 tests for parse, flag, refine, assemble
│   ├── test_crag_graph.py           # 6 tests for graph logic + integration
│   └── test_ingestion.py            # 5 tests for chunker
│
├── conftest.py
├── requirements.txt
└── .env.example
```

---

## LangGraph Architecture

### CRAG Graph

```
retrieve → grade ──┬──(AMBIGUOUS/all IRRELEVANT + passes < 2)──▶ rewrite ─┐
                   │                                                         │
                   └──(RELEVANT / max passes)──▶ refine → assemble → END ◀─┘
```

- **State**: `CRAGState` TypedDict (query, active_query, chunks, graded_chunks, refined_chunks, context, sources…)
- **Conditional edge**: `_should_rewrite()` — loops back to `retrieve` for at most 2 passes total

### Analysis Graph

```
parse_report → flag_indicators → run_crag (sub-graph) → generate_narrative → END
```

- **State**: `AnalysisState` TypedDict
- `run_crag_node` calls the compiled CRAG graph as a sub-graph

---

## Diagnostic Engine (No ML)

| Flag | Trigger |
|------|---------|
| Hyperandrogenism | Testosterone > 82, Free T > 1.9, DHEAS > 430 |
| Insulin Resistance | HOMA-IR > 2.5, Fasting Insulin > 20, Glucose > 99 |
| Polycystic Morphology Proxy | AMH > 3.5, LH/FSH ≥ 2.0 |
| Thyroid | TSH out of 0.4–4.0 range |
| Prolactin | Prolactin > 25 |
| Metabolic Risk | Score 0–4 (cholesterol, TG, HDL, waist, BMI) |
| Critical | Any value > 1.5× upper or < 0.7× lower limit |

> ⚠️ **Indicators only — not a diagnosis. Always refer to a qualified healthcare provider.**

---

## Running Tests

```bash
python3 -m pytest tests/ -v   # 30 tests, no API key required
```

## Re-ingest after adding documents

```bash
python3 -m src.ingestion.run_ingest --force
```

---

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1PVqy7EpJrK35XT2RTjvr-wAcbYqpas8K?usp=sharing)

## Dataset & Model Credits

| Component | Source |
|-----------|--------|
| Clinical tabular data | [PCOS Dataset — Kaggle (prasoonkottarathil)](https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos) — 541 patients, 10 Indian hospitals |
| Ultrasound images | [PCOS Ultrasound Dataset — Kaggle](https://www.kaggle.com/datasets/anaselmasry/polycystic-ovary-syndrome-pcos-ultrasound-dataset) — 1468 labeled scans |
| PCOS Clinical Guidelines | 2023 International Evidence-based Guideline for PCOS Assessment and Management |
| Pretrained backbone | ResNet18 — ImageNet1K V1 (torchvision) |

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-green)
![Gemini](https://img.shields.io/badge/Gemini-API-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-teal)
![CatBoost](https://img.shields.io/badge/CatBoost-latest-yellow)

```
LangGraph · ChromaDB · Gemini API · FastAPI
PyTorch · torchvision · CatBoost · scikit-learn
pandas · NumPy · Pillow
```

---

> ⚠️ **Medical Disclaimer:** This system is a research tool only. All model outputs are for educational and research purposes and do not constitute medical advice or diagnosis. Always consult a qualified healthcare professional.
