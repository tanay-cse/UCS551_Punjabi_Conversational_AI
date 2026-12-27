"""P10: Authorized one-shot final evaluation on sealed test set (UCS551 Task 9).

Follows configs/p10_frozen_evaluation_protocol.json verbatim:
- Verifies test_SEALED.csv SHA-256 against frozen expected hash BEFORE unsealing.
- Records exact ISO-8601 unsealing timestamp.
- Evaluates all 13 frozen models (6 traditional ML + 7 pure NumPy ScratchDNNs) strictly
  fitted on data/splits/train.csv ONLY (NO train+val refit, NO tuning, NO seed selection).
- Executes protocol-specified 3x3 cross-representation transfer & equal-budget check
  for the 6 principal candidates.
- Persists raw per-utterance, per-seed predictions immediately so all subsequent metrics,
  plots, bootstrap CIs, and error analyses run without ever re-evaluating test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.p9_novelty_and_selection import (
    DNN_CANDIDATES,
    ML_CANDIDATES,
    fit_source_features,
    make_ml_estimator,
    train_dnn_once,
)
from src.models.p4_transfer_and_equal_budget import (
    provenance_stats,
    sample_mixed_105_1per_group,
    sample_mixed_105_35groups,
)
from src.models.p5_verify_and_baseline import CLASS_TO_IDX, CLASSES
from src.models.scratch_dnn import ScratchDNN
from src.optimization.optimizers import create_optimizer
from src.optimization.regularization import train_regularized_dnn
from src.preprocessing.p2_features import compute_oov_and_zero_rates, normalize_text
from src.preprocessing.p3_feature_experiments import REPS, SafeSelectKBest, WORD_PATTERN

PROTO_JSON = ROOT / "configs/p10_frozen_evaluation_protocol.json"
TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
TEST_CSV = ROOT / "data/splits/test_SEALED.csv"
TAB_DIR = ROOT / "results/tables"

RAW_PREDS_JSON = TAB_DIR / "p10_test_predictions_raw.json"
TIMING_JSON = TAB_DIR / "p10_test_timing_and_sizes.json"
AUDIT_JSON = TAB_DIR / "p10_evaluation_audit.json"
TRANSFER_JSON = TAB_DIR / "p10_test_transfer_and_budget.json"

SEEDS = [42, 43, 44, 45, 46]
NUM_CLASSES = 5

EXTRA_ML_SPECS = [
    ("ml_knn", "KNN (k=11, cosine, distance)", lambda: KNeighborsClassifier(n_neighbors=11, weights="distance", metric="cosine"), "predict_proba"),
    ("ml_decision_tree", "Decision Tree (gini, unbounded)", lambda: DecisionTreeClassifier(criterion="gini", max_depth=None, min_samples_split=2, random_state=42), "predict_proba"),
    ("ml_random_forest", "Random Forest (200 trees)", lambda: RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=2, random_state=42, n_jobs=1), "predict_proba"),
]

EXTRA_DNN_SPECS = [
    {
        "model_id": "dnn_p6_mbgd_stable",
        "label": "DNN P6 MBGD (lr=0.1, ReLU, 64-32)",
        "hidden_dims": [64, 32], "activation": "relu", "init": "he",
        "opt_type": "minibatch_gd", "opt_kwargs": {"lr": 0.1},
        "batch_size": 32, "epochs": 150, "l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.0,
    },
    {
        "model_id": "dnn_p6_momentum",
        "label": "DNN P6 Momentum (lr=0.05, b=0.9, ReLU)",
        "hidden_dims": [64, 32], "activation": "relu", "init": "he",
        "opt_type": "momentum", "opt_kwargs": {"lr": 0.05, "beta": 0.9},
        "batch_size": 32, "epochs": 150, "l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.0,
    },
    {
        "model_id": "dnn_p6_rmsprop",
        "label": "DNN P6 RMSProp (lr=0.001, rho=0.9, ReLU)",
        "hidden_dims": [64, 32], "activation": "relu", "init": "he",
        "opt_type": "rmsprop", "opt_kwargs": {"lr": 0.001, "rho": 0.9, "eps": 1e-8},
        "batch_size": 32, "epochs": 150, "l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.0,
    },
    {
        "model_id": "dnn_p6_adam",
        "label": "DNN P6 Adam (lr=0.001, ReLU, 64-32)",
        "hidden_dims": [64, 32], "activation": "relu", "init": "he",
        "opt_type": "adam", "opt_kwargs": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
        "batch_size": 32, "epochs": 150, "l1_lambda": 0.0, "l2_lambda": 0.0, "dropout_rate": 0.0,
    },
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_PREDS_JSON.exists() and TIMING_JSON.exists() and AUDIT_JSON.exists() and TRANSFER_JSON.exists() and not args.force:
        print("P10 persisted sealed-test outputs already exist; skipping re-evaluation.")
        return

    # 1. Pre-unseal verification
    proto = json.loads(PROTO_JSON.read_text(encoding="utf-8"))
    actual_test_sha = sha256_file(TEST_CSV)
    assert actual_test_sha == proto["expected_test_sha256"], (
        f"SEALED TEST HASH MISMATCH: {actual_test_sha} != {proto['expected_test_sha256']}"
    )
    unseal_timestamp = datetime.now().astimezone().isoformat()
    print(f"[UNSEALED] test_SEALED.csv SHA-256 verified at {unseal_timestamp}")

    train_df = pd.read_csv(TRAIN_CSV, encoding="utf-8")
    val_df = pd.read_csv(VAL_CSV, encoding="utf-8")
    test_df = pd.read_csv(TEST_CSV, encoding="utf-8")

    # Strict leakage & provenance checks
    assert len(train_df) == 315 and train_df["group_id"].nunique() == 105
    assert len(val_df) == 69 and (val_df["ai_assisted"] == False).all()
    assert len(test_df) == 66 and test_df["group_id"].nunique() == 22
    assert (test_df["ai_assisted"] == False).all()
    assert len(set(train_df["group_id"]) & set(test_df["group_id"])) == 0
    assert len(set(val_df["group_id"]) & set(test_df["group_id"])) == 0
    assert len(set(train_df["scenario_family_id"]) & set(test_df["scenario_family_id"])) == 0
    assert len(set(val_df["scenario_family_id"]) & set(test_df["scenario_family_id"])) == 0

    train_df["norm_text"] = train_df["text"].apply(normalize_text)
    test_df["norm_text"] = test_df["text"].apply(normalize_text)

    tr_texts = train_df["norm_text"].tolist()
    te_texts = test_df["norm_text"].tolist()
    y_tr = train_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_te = test_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    # Fit primary feature pipeline strictly on train.csv ONLY
    vec_full, sel_full, X_tr_full, raw_vocab_full, eff_dim_full = fit_source_features("char_tfidf", tr_texts, y_tr, k=2000)
    X_te_full = sel_full.transform(vec_full.transform(te_texts)).toarray().astype(np.float64)

    raw_preds: dict = {
        "protocol_version": proto["protocol_version"],
        "unseal_timestamp": unseal_timestamp,
        "test_meta": {
            "sample_id": test_df["sample_id"].tolist(),
            "group_id": test_df["group_id"].tolist(),
            "scenario_family_id": test_df["scenario_family_id"].tolist(),
            "linguistic_representation": test_df["linguistic_representation"].tolist(),
            "intent": test_df["intent"].tolist(),
            "y_true": y_te.tolist(),
            "text": test_df["text"].tolist(),
        },
        "models": {},
    }
    timing_records: list[dict] = []

    # 2. Evaluate all 6 Traditional ML models
    all_ml_specs = [
        (mc["model_id"], mc["label"], lambda mid=mc["model_id"]: make_ml_estimator(mid), "decision_function" if mc["model_id"] == "ml_linear_svm" else "predict_proba", mc["model_id"] in {x["model_id"] for x in ML_CANDIDATES})
        for mc in ML_CANDIDATES
    ] + [(mid, lbl, fn, sm, False) for mid, lbl, fn, sm in EXTRA_ML_SPECS]

    for mid, lbl, maker, score_method, is_principal in all_ml_specs:
        e2e_tr, mod_tr, e2e_inf, mod_inf = [], [], [], []
        clf_final = None
        for _ in range(5):
            t0 = time.perf_counter()
            v_r, s_r, Xtr_r, _, _ = fit_source_features("char_tfidf", tr_texts, y_tr, k=2000)
            clf_r = maker()
            tm0 = time.perf_counter()
            clf_r.fit(Xtr_r, y_tr)
            mod_tr.append((time.perf_counter() - tm0) * 1000.0)
            e2e_tr.append((time.perf_counter() - t0) * 1000.0)

            ti0 = time.perf_counter()
            Xte_r = s_r.transform(v_r.transform(te_texts)).toarray().astype(np.float64)
            tmi0 = time.perf_counter()
            _ = clf_r.predict(Xte_r)
            mod_inf.append((time.perf_counter() - tmi0) * 1000.0)
            e2e_inf.append((time.perf_counter() - ti0) * 1000.0)
            clf_final = clf_r

        preds = clf_final.predict(X_te_full)
        scores = clf_final.predict_proba(X_te_full) if score_method == "predict_proba" else clf_final.decision_function(X_te_full)
        raw_preds["models"][mid] = {
            "label": lbl,
            "family": "Traditional ML",
            "is_principal": bool(is_principal),
            "score_method": score_method,
            "seeds": [42],
            "per_seed": {
                "42": {
                    "y_pred": preds.tolist(),
                    "scores": np.round(scores, 6).tolist(),
                }
            },
        }
        clf_kb = len(pickle.dumps(clf_final)) / 1024.0
        full_kb = len(pickle.dumps((vec_full, sel_full, clf_final))) / 1024.0
        if mid == "ml_naive_bayes":
            n_params = int(clf_final.feature_log_prob_.size + clf_final.class_log_prior_.size)
        elif hasattr(clf_final, "coef_"):
            n_params = int(clf_final.coef_.size + clf_final.intercept_.size)
        else:
            n_params = None
        timing_records.append({
            "model_id": mid, "label": lbl, "family": "Traditional ML", "is_principal": bool(is_principal),
            "parameter_count": n_params,
            "serialized_model_kb": round(clf_kb, 2), "serialized_full_kb": round(full_kb, 2),
            "e2e_train_ms_median": round(float(np.median(e2e_tr)), 2),
            "e2e_train_ms_iqr": round(float(np.percentile(e2e_tr, 75) - np.percentile(e2e_tr, 25)), 2),
            "model_train_ms_median": round(float(np.median(mod_tr)), 2),
            "e2e_infer_ms_median": round(float(np.median(e2e_inf)), 3),
            "model_infer_ms_median": round(float(np.median(mod_inf)), 3),
        })
        print(f"[EVAL ML] {mid}")

    # 3. Evaluate all 7 Pure NumPy Scratch DNN models (fixed seeds 42-46)
    principal_dnn_ids = {x["model_id"] for x in DNN_CANDIDATES}
    for cfg in DNN_CANDIDATES + EXTRA_DNN_SPECS:
        mid = cfg["model_id"]
        lbl = cfg["label"]
        is_principal = mid in principal_dnn_ids
        e2e_tr, mod_tr, e2e_inf, mod_inf = [], [], [], []
        per_seed = {}
        m_s42 = None
        for seed in SEEDS:
            t0 = time.perf_counter()
            v_r, s_r, Xtr_r, _, _ = fit_source_features("char_tfidf", tr_texts, y_tr, k=2000)
            tm0 = time.perf_counter()
            m_r, _ = train_dnn_once(cfg, Xtr_r, y_tr, seed)
            mod_tr.append((time.perf_counter() - tm0) * 1000.0)
            e2e_tr.append((time.perf_counter() - t0) * 1000.0)

            ti0 = time.perf_counter()
            Xte_r = s_r.transform(v_r.transform(te_texts)).toarray().astype(np.float64)
            tmi0 = time.perf_counter()
            probs = m_r.predict_proba(Xte_r)
            preds = np.argmax(probs, axis=1)
            mod_inf.append((time.perf_counter() - tmi0) * 1000.0)
            e2e_inf.append((time.perf_counter() - ti0) * 1000.0)

            per_seed[str(seed)] = {
                "y_pred": preds.tolist(),
                "scores": np.round(probs, 6).tolist(),
            }
            if seed == 42:
                m_s42 = m_r

        raw_preds["models"][mid] = {
            "label": lbl,
            "family": "Scratch NumPy DNN",
            "is_principal": bool(is_principal),
            "score_method": "predict_proba",
            "seeds": SEEDS,
            "per_seed": per_seed,
        }
        clf_kb = len(pickle.dumps((m_s42.weights, m_s42.biases))) / 1024.0
        full_kb = len(pickle.dumps((vec_full, sel_full, m_s42.weights, m_s42.biases))) / 1024.0
        timing_records.append({
            "model_id": mid, "label": lbl, "family": "Scratch NumPy DNN", "is_principal": bool(is_principal),
            "parameter_count": m_s42.count_parameters(),
            "serialized_model_kb": round(clf_kb, 2), "serialized_full_kb": round(full_kb, 2),
            "e2e_train_ms_median": round(float(np.median(e2e_tr)), 2),
            "e2e_train_ms_iqr": round(float(np.percentile(e2e_tr, 75) - np.percentile(e2e_tr, 25)), 2),
            "model_train_ms_median": round(float(np.median(mod_tr)), 2),
            "e2e_infer_ms_median": round(float(np.median(e2e_inf)), 3),
            "model_infer_ms_median": round(float(np.median(mod_inf)), 3),
        })
        print(f"[EVAL DNN] {mid}")

    # Persist primary predictions immediately
    RAW_PREDS_JSON.write_text(json.dumps(raw_preds, indent=2), encoding="utf-8")
    TIMING_JSON.write_text(json.dumps(timing_records, indent=2), encoding="utf-8")

    # 4. Protocol-specified 3x3 cross-representation transfer & equal-budget check on test_SEALED.csv
    reps_te = test_df["linguistic_representation"].values
    transfer_rows = []
    for vec_name in ["word_tfidf", "char_tfidf"]:
        for src_rep in REPS:
            src_df = train_df[train_df["linguistic_representation"] == src_rep].copy()
            y_src = src_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
            v_s, s_s, X_src, raw_v, eff_d = fit_source_features(vec_name, src_df["norm_text"].tolist(), y_src, k=2000)

            tgt_mats = {}
            for tgt_rep in REPS:
                mask = reps_te == tgt_rep
                txt_t = test_df.loc[mask, "norm_text"].tolist()
                oov = compute_oov_and_zero_rates(v_s, txt_t)
                Xm = s_s.transform(v_s.transform(txt_t)).toarray().astype(np.float64)
                tgt_mats[tgt_rep] = (Xm, y_te[mask], oov)
            X_te_src = s_s.transform(v_s.transform(te_texts)).toarray().astype(np.float64)

            for mc in ML_CANDIDATES:
                clf = make_ml_estimator(mc["model_id"])
                clf.fit(X_src, y_src)
                ov_p = clf.predict(X_te_src)
                for tgt_rep in REPS:
                    Xm, ym, oov = tgt_mats[tgt_rep]
                    tp = clf.predict(Xm)
                    transfer_rows.append({
                        "vectorizer": vec_name, "model_id": mc["model_id"], "family": "Traditional ML",
                        "source_rep": src_rep, "target_rep": tgt_rep, "seed": 42,
                        "source_vocab_raw": raw_v, "effective_feature_dim": eff_d,
                        "all_zero_vector_rate": oov["all_zero_rate"], "word_oov_rate": oov["word_oov_rate"],
                        "y_true": ym.tolist(), "y_pred": tp.tolist(), "overall_y_pred": ov_p.tolist(),
                    })

            for dc in DNN_CANDIDATES:
                for seed in SEEDS:
                    m_d, _ = train_dnn_once(dc, X_src, y_src, seed)
                    ov_p = m_d.predict(X_te_src)
                    for tgt_rep in REPS:
                        Xm, ym, oov = tgt_mats[tgt_rep]
                        tp = m_d.predict(Xm)
                        transfer_rows.append({
                            "vectorizer": vec_name, "model_id": dc["model_id"], "family": "Scratch NumPy DNN",
                            "source_rep": src_rep, "target_rep": tgt_rep, "seed": seed,
                            "source_vocab_raw": raw_v, "effective_feature_dim": eff_d,
                            "all_zero_vector_rate": oov["all_zero_rate"], "word_oov_rate": oov["word_oov_rate"],
                            "y_true": ym.tolist(), "y_pred": tp.tolist(), "overall_y_pred": ov_p.tolist(),
                        })

    eq_rows = []
    full_hum = round(100.0 * float((train_df["ai_assisted"] == False).mean()), 2)
    for reg_name in ["mixed_105_1per_group", "mixed_105_35groups", "mixed_315_all"]:
        for seed in (SEEDS if reg_name != "mixed_315_all" else [42]):
            if reg_name == "mixed_105_1per_group":
                sub_df = sample_mixed_105_1per_group(train_df, seed)
            elif reg_name == "mixed_105_35groups":
                sub_df = sample_mixed_105_35groups(train_df, seed)
            else:
                sub_df = train_df.copy()
            prov = provenance_stats(sub_df, full_hum)
            y_sub = sub_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
            v_e, s_e, X_sub, _, eff_d = fit_source_features("char_tfidf", sub_df["norm_text"].tolist(), y_sub, k=2000)
            X_te_e = s_e.transform(v_e.transform(te_texts)).toarray().astype(np.float64)

            for mc in ML_CANDIDATES:
                clf = make_ml_estimator(mc["model_id"])
                clf.fit(X_sub, y_sub)
                eq_rows.append({
                    "regime": reg_name, "seed": seed, "model_id": mc["model_id"], "family": "Traditional ML",
                    "human_pct": prov["human_pct"], "y_pred": clf.predict(X_te_e).tolist(),
                })
            for dc in DNN_CANDIDATES:
                dnn_seeds = [seed] if reg_name != "mixed_315_all" else SEEDS
                for ds in dnn_seeds:
                    m_e, _ = train_dnn_once(dc, X_sub, y_sub, ds)
                    eq_rows.append({
                        "regime": reg_name, "seed": ds, "model_id": dc["model_id"], "family": "Scratch NumPy DNN",
                        "human_pct": prov["human_pct"], "y_pred": m_e.predict(X_te_e).tolist(),
                    })

    TRANSFER_JSON.write_text(json.dumps({"y_true_all": y_te.tolist(), "transfer_rows": transfer_rows, "equal_budget_rows": eq_rows}, indent=2), encoding="utf-8")

    # 5. Audit record
    audit = {
        "phase": "P10",
        "protocol_version": proto["protocol_version"],
        "unseal_timestamp": unseal_timestamp,
        "completion_timestamp": datetime.now().astimezone().isoformat(),
        "test_set_path": "data/splits/test_SEALED.csv",
        "test_sha256_verified": actual_test_sha,
        "train_sha256": sha256_file(TRAIN_CSV),
        "val_sha256": sha256_file(VAL_CSV),
        "n_test_utterances": int(len(test_df)),
        "n_test_groups": int(test_df["group_id"].nunique()),
        "test_ai_assisted_rows": 0,
        "train_only_fit_verified": True,
        "zero_group_overlap_verified": True,
        "test_used_for_tuning": False,
        "train_plus_val_refit": False,
        "raw_vocab_full_train": raw_vocab_full,
        "effective_feature_dim": eff_dim_full,
        "n_models_evaluated": len(raw_preds["models"]),
        "raw_preds_sha256": sha256_file(RAW_PREDS_JSON),
        "status": "OFFICIALLY_EVALUATED",
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[P10 DONE] Evaluated {len(raw_preds['models'])} frozen models & persisted all predictions.")


if __name__ == "__main__":
    main()
