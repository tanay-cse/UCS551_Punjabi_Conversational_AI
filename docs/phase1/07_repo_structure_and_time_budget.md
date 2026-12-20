# Phase 1.7: Repository Structure and Realistic Time Budget

## 1. Repository Structure (Mapped to UCS551 Deliverables)

```text
c:\UCS551_Punjabi_Conversational_AI\
├── README.md
├── docs/
│   └── phase1/                      # Phase 1 protocols, taxonomy, schema, QA, time budget
├── data/
│   ├── raw/                         # [Deliverable 1] Raw collected data + provenance
│   ├── processed/                   # [Deliverable 2] Cleaned, verified, annotated dataset
│   └── splits/                      # Frozen group-aware train/val/test splits
├── src/
│   ├── data_collection/             # [Deliverable 3] Public scenario scraper + QA audit scripts
│   ├── preprocessing/               # Text normalization, BoW/TF-IDF, Chi2/MI/TruncatedSVD
│   ├── models/                      # Classical ML wrappers + NumPy-only scratch DNN
│   ├── optimization/                # [Deliverable 7] Scratch BGD, SGD, MBGD, Momentum, RMSProp, Adam
│   └── evaluation/                  # Metrics, 3x3 transfer matrix, OOV/zero-vector diagnostics, plots
├── notebooks/
│   ├── 01_preprocessing_eda.ipynb   # [Deliverable 4] EDA, cleaning, feature extraction
│   ├── 02_ml_baselines.ipynb        # [Deliverable 5] KNN, DT, RF, NB + CV tuning
│   └── 03_dnn_experiments.ipynb     # [Deliverable 6] Scratch DNN, gradient check, tuning, reg
├── results/
│   ├── tables/                      # [Deliverable 8] Comparative CSV/Markdown tables
│   └── figures/                     # [Deliverable 8] Mandatory & diagnostic visualizations
├── report/                          # [Deliverable 9] Final UCS551 project report
└── tests/                           # Unit tests (leakage checks, gradient check, optimizer sanity)
```

## 2. Realistic Time Budget (Dec 20 – Dec 25, 2026)
**Constraint Check:** Current date is **December 20, 2026 (21:44 IST)** and the submission deadline is **December 25, 2026**. With ~8–10 working hours/day across Dec 21–25, the total available budget is **~42–45 hours**. The schedule below prioritizes all mandatory UCS551 requirements and the 3 primary research experiments without scope creep.

| Phase | Target Window | Est. Hours | Key Deliverables & Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1: Protocol & Setup** | Dec 20 (Night) | 2.0 h | Literature gap, taxonomy, schema, pilot plan, QA/go-nogo, repo skeleton (**GATE 1: Protocol Approval**) |
| **Phase 2: Pilot & Expansion** | Dec 21 (Morning–Afternoon) | 8.0 h | Public scenario script + 50-base-query pilot (150 rows) -> QA Audit (**GATE 2: Go/No-Go**) -> Scale to 300 base queries (900 rows) + frozen group-aware splits |
| **Phase 3: EDA, Features & ML** | Dec 21 (Evening) – Dec 22 (Morning) | 7.0 h | `01_preprocessing_eda.ipynb`, BoW & TF-IDF (word vs char), Chi2/MI/TruncatedSVD, KNN/DT/RF/NB + CV tuning (`02_ml_baselines.ipynb`) |
| **Phase 4: Scratch DNN & Optimizers** | Dec 22 (Afternoon) – Dec 23 (Afternoon) | 10.0 h | NumPy-only DNN (3 inits, 4 activations, Softmax + CCE), **numerical gradient check**, 6 optimizers in `src/optimization/`, sequential controlled tuning, 4 regularizers (L1, L2, inverted dropout, early stopping) |
| **Phase 5: Primary Research Experiments** | Dec 23 (Evening) – Dec 24 (Afternoon) | 8.0 h | (1) 3×3 Cross-representation transfer matrix, (2) Word vs Char robustness + OOV/zero-vector diagnostics, (3) Equal-budget single vs mixed training, Error analysis |
| **Phase 6: Visualizations, Report & Packaging** | Dec 24 (Evening) – Dec 25 (Morning) | 7.0 h | All mandatory plots, comparative tables, final UCS551 report, ZIP verification |
| **Buffer** | Dec 25 (Afternoon) | 3.0 h | Final reproducibility run & submission check before deadline |

*Note on Optional Calibration:* Confidence calibration (ECE / temperature scaling) is **deferred** until Phases 1–6 pass 100% verification.
