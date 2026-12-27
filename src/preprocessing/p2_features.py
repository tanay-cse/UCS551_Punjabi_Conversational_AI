"""P2: Exploratory Data Analysis (train + aggregate split stats) & train-only feature extraction.

Strictly NEVER opens or inspects data/splits/test_SEALED.csv!
Fits all BoW / TF-IDF (word + char_wb) vectorizers on train.csv ONLY.
"""

import json
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
SPLIT_META = ROOT / "data/splits/split_metadata.json"

FEAT_DIR = ROOT / "data/features"
FIG_DIR = ROOT / "results/figures"
TAB_DIR = ROOT / "results/tables"


def normalize_text(text: str) -> str:
    """Lightweight normalization preserving Gurmukhi Unicode and script cues."""
    t = str(text).strip()
    # Lowercase Latin characters only (Gurmukhi has no case)
    t = t.lower()
    t = re.sub(r"[\u0964\u0965]", " ", t)  # normalize danda/double-danda to space
    t = re.sub(r"\s+", " ", t).strip()
    return t


def compute_oov_and_zero_rates(vec, val_texts: list[str]) -> dict:
    """Compute token OOV rate and all-zero feature-vector rate against train-fit vocab."""
    X_val = vec.transform(val_texts)
    row_norms = np.asarray(X_val.multiply(X_val).sum(axis=1)).ravel()
    zero_rate = float(np.mean(row_norms == 0.0))
    if vec.analyzer == "word":
        vocab = vec.vocabulary_
        tok_fn = vec.build_tokenizer()
        total_toks, oov_toks = 0, 0
        for txt in val_texts:
            toks = tok_fn(txt)
            total_toks += len(toks)
            oov_toks += sum(1 for tk in toks if tk not in vocab)
        oov_rate = float(oov_toks / max(total_toks, 1))
    else:
        oov_rate = None  # char_wb n-gram OOV reported via analyzer directly below
    return {"all_zero_rate": round(zero_rate, 4), "word_oov_rate": round(oov_rate, 4) if oov_rate is not None else None}


def main() -> None:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV, encoding="utf-8")
    val_df = pd.read_csv(VAL_CSV, encoding="utf-8")
    meta = json.loads(SPLIT_META.read_text(encoding="utf-8"))

    train_df["norm_text"] = train_df["text"].apply(normalize_text)
    val_df["norm_text"] = val_df["text"].apply(normalize_text)
    train_df["char_len"] = train_df["norm_text"].str.len()
    train_df["word_len"] = train_df["norm_text"].str.split().str.len()

    # EDA plots (train only for text stats; aggregate counts from split metadata)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 4))
    counts = train_df.groupby(["intent", "linguistic_representation"]).size().unstack(fill_value=0)
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Training Set: Intent × Linguistic Representation Distribution (n=315)")
    ax.set_ylabel("Utterance Count")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p2_class_representation_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=train_df, x="linguistic_representation", y="word_len", ax=ax)
    ax.set_title("Training Set: Utterance Length (Words) by Representation")
    ax.set_ylabel("Word Count")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p2_train_length_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    split_names = ["train", "val", "test_SEALED"]
    hum = [meta["splits"][s]["human_independent"] for s in split_names]
    ai = [meta["splits"][s]["ai_assisted_or_edited"] for s in split_names]
    x = np.arange(len(split_names))
    ax.bar(x, hum, label="Independently Human-Authored")
    ax.bar(x, ai, bottom=hum, label="AI-Assisted / AI-Edited (train only)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Train (105g)", "Val (23g)", "Test SEALED (22g)"])
    ax.set_ylabel("Utterances")
    ax.set_title("Authorship Composition Across Frozen 70/15/15 Splits")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p2_provenance_composition.png", dpi=150)
    plt.close(fig)

    # Fit 4 feature extractors strictly on train.csv ONLY
    # Note: custom token_pattern keeps Gurmukhi Unicode combining marks/letters intact
    WORD_PATTERN = r"(?u)\b[\w\u0A00-\u0A7F]+\b"
    extractors = {
        "word_bow": CountVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=WORD_PATTERN),
        "word_tfidf": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=WORD_PATTERN, sublinear_tf=True),
        "char_bow": CountVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
        "char_tfidf": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
    }

    feat_summary = {}
    for name, vec in extractors.items():
        X_tr = vec.fit_transform(train_df["norm_text"].tolist())
        X_va = vec.transform(val_df["norm_text"].tolist())
        sparse.save_npz(FEAT_DIR / f"{name}_train.npz", X_tr)
        sparse.save_npz(FEAT_DIR / f"{name}_val.npz", X_va)
        with (FEAT_DIR / f"{name}_vectorizer.pkl").open("wb") as f:
            pickle.dump(vec, f)

        # In-rep vs cross-rep val diagnostics (previewing RQ2 — strictly val, NEVER test!)
        rep_diag = {}
        for rep in ["gurmukhi", "romanized", "code_mixed"]:
            sub_val = val_df[val_df["linguistic_representation"] == rep]["norm_text"].tolist()
            rep_diag[rep] = compute_oov_and_zero_rates(vec, sub_val)

        feat_summary[name] = {
            "vocab_size": len(vec.vocabulary_),
            "train_shape": list(X_tr.shape),
            "val_shape": list(X_va.shape),
            "train_nnz_density": round(float(X_tr.nnz / (X_tr.shape[0] * X_tr.shape[1])), 5),
            "val_diagnostics_by_rep": rep_diag,
        }

    # Cross-representation OOV diagnostic (fit word_tfidf on ONE train rep, measure on val reps)
    cross_rep_diag = {}
    for tr_rep in ["gurmukhi", "romanized", "code_mixed"]:
        sub_tr = train_df[train_df["linguistic_representation"] == tr_rep]["norm_text"].tolist()
        wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), token_pattern=WORD_PATTERN)
        wv.fit(sub_tr)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        cv.fit(sub_tr)
        cross_rep_diag[tr_rep] = {}
        for va_rep in ["gurmukhi", "romanized", "code_mixed"]:
            sub_va = val_df[val_df["linguistic_representation"] == va_rep]["norm_text"].tolist()
            cross_rep_diag[tr_rep][va_rep] = {
                "word_1g": compute_oov_and_zero_rates(wv, sub_va),
                "char_3_5g": compute_oov_and_zero_rates(cv, sub_va),
            }

    eda = {
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "sealed_test_touched": False,
        "train_missing_text": int(train_df["text"].isna().sum()),
        "train_length_by_rep": {
            f"{col}_{stat}": {k: round(float(v), 2) for k, v in vals.items()}
            for (col, stat), vals in train_df.groupby("linguistic_representation")[["char_len", "word_len"]].agg(["mean", "min", "max"]).to_dict().items()
        },
        "train_speech_act_dist": train_df["speech_act"].value_counts().to_dict(),
        "features_fit_on_train_only": feat_summary,
        "cross_rep_val_oov_zero_preview": cross_rep_diag,
    }
    (TAB_DIR / "p2_eda_summary.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")
    (TAB_DIR / "p2_feature_summary.json").write_text(json.dumps(feat_summary, indent=2), encoding="utf-8")
    print(json.dumps(eda, indent=2))


if __name__ == "__main__":
    main()
