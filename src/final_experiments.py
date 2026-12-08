"""Final-stage experiments for the CS 6120 project.

Run from the project root (the folder that contains pyproject.toml):

    python src/final_experiments.py --step lodo        # cross-domain generalization
    python src/final_experiments.py --step confusion   # error analysis
    python src/final_experiments.py --step holm        # multiple-comparison correction
    python src/final_experiments.py --step tfidf       # character n-gram baseline (needs raw text)
    python src/final_experiments.py --step all

Inputs (already produced by notebooks/02_update2.ipynb):
    experiments/update2/style_features_full_clean_v1/full_style_features.csv
    experiments/update2/group_split_full_clean_v1.csv
For --step tfidf only: the raw corpus CSVs in
    ../Ship_of_theseus_paraphrased_copus/paraphrased_datasets/

Outputs: experiments/final/*.csv and figures/final/*.png
"""

from __future__ import annotations

import argparse
from collections import Counter
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 6120
DOMAINS = ["cmv", "eli5", "sci_gen", "tldr", "wp", "xsum", "yelp"]
CONFIGS = ["chatgpt", "palm", "pegasus(full)", "pegasus(slight)",
           "dipper", "dipper(low)", "dipper(high)"]
CONFIG_LABELS = {
    "chatgpt": "ChatGPT", "palm": "PaLM", "pegasus(full)": "Pegasus full",
    "pegasus(slight)": "Pegasus slight", "dipper": "DIPPER",
    "dipper(low)": "DIPPER low", "dipper(high)": "DIPPER high",
}
FAMILY_MAP = {
    "chatgpt": "ChatGPT", "palm": "PaLM",
    "pegasus(full)": "Pegasus", "pegasus(slight)": "Pegasus",
    "dipper": "DIPPER", "dipper(low)": "DIPPER", "dipper(high)": "DIPPER",
}
FAMILIES = ["ChatGPT", "PaLM", "Pegasus", "DIPPER"]
FAMILY_COUNTS = Counter(FAMILY_MAP.values())
SAMPLE_KEYS = ["domain", "source", "key"]
IDENTITY = SAMPLE_KEYS + ["version_name"]
POS_TAGS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
            "PART", "PRON", "PROPN", "SCONJ", "SYM", "VERB", "X", "PUNCT"]
# Same 16 features as the notebook (trajectory_features).
FEATURES = [f"pos_{t}" for t in POS_TAGS if t not in {"INTJ", "SYM", "X", "PUNCT"}] + [
    "mean_sentence_length", "sentence_length_cv", "mean_dependency_depth"]
C_GRID = [0.01, 0.1, 1.0, 10.0]

VERSION_META = {"original": ("original", 0)}
for _c in CONFIGS:
    for _i in range(1, 4):
        VERSION_META["_".join([_c] * _i)] = (_c, _i)


# --------------------------------------------------------------------------- #
# Paths and data loading
# --------------------------------------------------------------------------- #
def find_root() -> Path:
    for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (p / "pyproject.toml").is_file() and (p / "notebooks").is_dir():
            return p
    raise FileNotFoundError("Run this script inside the project directory.")


ROOT = find_root()
FEATURE_PATH = ROOT / "experiments/update2/style_features_full_clean_v1/full_style_features.csv"
SPLIT_PATH = ROOT / "experiments/update2/group_split_full_clean_v1.csv"
OUT = ROOT / "experiments/final"
FIG = ROOT / "figures/final"


def load_features() -> pd.DataFrame:
    usecols = IDENTITY + ["mean_sentence_length", "sentence_length_cv",
                          "mean_dependency_depth"] + [f"pos_{t}" for t in POS_TAGS]
    df = pd.read_csv(FEATURE_PATH, usecols=usecols,
                     dtype={c: str for c in IDENTITY},
                     keep_default_na=False, na_values=[""])
    splits = pd.read_csv(SPLIT_PATH, dtype=str, keep_default_na=False)
    df = df.merge(splits, on=["domain", "key"], how="left", validate="many_to_one")
    assert df["split"].notna().all()
    meta = pd.DataFrame(
        [(v, c, i) for v, (c, i) in VERSION_META.items()],
        columns=["version_name", "configuration", "iteration"])
    df = df.merge(meta, on="version_name", how="left", validate="many_to_one")
    df["stage"] = "T" + df["iteration"].astype(str)
    df["family"] = df["configuration"].map(FAMILY_MAP)
    df["weight"] = df["family"].map(lambda f: 1.0 / FAMILY_COUNTS[f] if isinstance(f, str) else np.nan)
    return df


def make_pipe(c: float, balanced: bool) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(
            C=c, class_weight="balanced" if balanced else None,
            solver="lbfgs", max_iter=3000, random_state=RANDOM_SEED)),
    ])


def fit_source_model(train, val, labels):
    """Seven-class source model; trained on T0 only, C tuned on validation macro-F1."""
    best, best_score = None, -1.0
    for c in C_GRID:
        m = make_pipe(c, balanced=True).fit(train[FEATURES], train["source"])
        s = f1_score(val["source"], m.predict(val[FEATURES]),
                     labels=labels, average="macro", zero_division=0)
        if s > best_score + 1e-12:
            best, best_score, best_c = m, s, c
    return best, best_c


def fit_family_model(train, val):
    """Four-family model; family-balanced sample weights, C tuned on weighted macro-F1."""
    w = train["weight"].to_numpy()
    w = w / w.mean()
    best, best_score = None, -1.0
    for c in C_GRID:
        m = make_pipe(c, balanced=False)
        m.fit(train[FEATURES], train["family"], scale__sample_weight=w, clf__sample_weight=w)
        s = f1_score(val["family"], m.predict(val[FEATURES]), labels=FAMILIES,
                     average="macro", sample_weight=val["weight"], zero_division=0)
        if s > best_score + 1e-12:
            best, best_score, best_c = m, s, c
    return best, best_c


def source_rows(frame, pred_col, labels, extra):
    """Macro-F1/accuracy for every configuration x round on a frame with predictions."""
    rows = []
    for cfg in CONFIGS:
        for it in range(4):
            v = "original" if it == 0 else "_".join([cfg] * it)
            sub = frame[frame["version_name"] == v]
            if len(sub) == 0:
                continue
            rows.append({**extra, "configuration": cfg, "iteration": it, "n": len(sub),
                         "accuracy": accuracy_score(sub["source"], sub[pred_col]),
                         "macro_f1": f1_score(sub["source"], sub[pred_col], labels=labels,
                                              average="macro", zero_division=0)})
    return rows


def family_rows(frame, extra):
    rows = []
    for it in [1, 2, 3, None]:
        sub = frame if it is None else frame[frame["iteration"] == it]
        if len(sub) == 0:
            continue
        rows.append({**extra, "round": "all" if it is None else f"T{it}", "n": len(sub),
                     "weighted_accuracy": accuracy_score(sub["family"], sub["pred"],
                                                         sample_weight=sub["weight"]),
                     "weighted_macro_f1": f1_score(sub["family"], sub["pred"], labels=FAMILIES,
                                                   average="macro", sample_weight=sub["weight"],
                                                   zero_division=0)})
    return rows


# --------------------------------------------------------------------------- #
# Step 1: leave-one-domain-out generalization (RQ2 + RQ3)
# --------------------------------------------------------------------------- #
def step_lodo(df: pd.DataFrame, seed_check: bool = True):
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    labels = sorted(df["source"].unique())
    t0 = df[df["iteration"] == 0]
    rw = df[df["iteration"] > 0]

    # In-distribution reference: model trained on all domains, scored per domain on test.
    src_all, c_all = fit_source_model(t0[t0.split == "train"], t0[t0.split == "validation"], labels)
    fam_all, cf_all = fit_family_model(rw[rw.split == "train"], rw[rw.split == "validation"])

    src_test = df[df.split == "test"].copy()
    src_test["pred"] = src_all.predict(src_test[FEATURES])
    fam_test = rw[rw.split == "test"].copy()
    fam_test["pred"] = fam_all.predict(fam_test[FEATURES])

    src_res, fam_res = [], []
    for dom in DOMAINS:
        # ---- in-distribution (all-domain model) on this domain's test originals
        sub = src_test[src_test.domain == dom]
        src_res += source_rows(sub, "pred", labels, {"domain": dom, "setting": "in_domain"})
        subf = fam_test[fam_test.domain == dom]
        fam_res += family_rows(subf, {"domain": dom, "setting": "in_domain"})

        # ---- held-out domain: train/validate only on the other six domains
        others = df[df.domain != dom]
        o0 = others[others.iteration == 0]
        m_src, c_src = fit_source_model(o0[o0.split == "train"], o0[o0.split == "validation"], labels)
        held = df[(df.domain == dom) & (df.split == "test")].copy()
        held["pred"] = m_src.predict(held[FEATURES])
        src_res += source_rows(held, "pred", labels, {"domain": dom, "setting": "held_out_domain"})

        orw = others[others.iteration > 0]
        m_fam, c_fam = fit_family_model(orw[orw.split == "train"], orw[orw.split == "validation"])
        heldf = held[held.iteration > 0].copy()
        heldf["pred"] = m_fam.predict(heldf[FEATURES])
        fam_res += family_rows(heldf, {"domain": dom, "setting": "held_out_domain"})
        print(f"[lodo] {dom}: done (C_src={c_src}, C_fam={c_fam})")

    src_df, fam_df = pd.DataFrame(src_res), pd.DataFrame(fam_res)
    src_df.to_csv(OUT / "lodo_source_by_domain.csv", index=False)
    fam_df.to_csv(OUT / "lodo_family_by_domain.csv", index=False)

    # ---- summary tables (T0 source macro-F1; T1 and T3 averaged over configurations)
    t0_tab = (src_df[(src_df.iteration == 0)]
              .pivot_table(index="domain", columns="setting", values="macro_f1")
              .reindex(DOMAINS))
    t0_tab["drop"] = t0_tab["in_domain"] - t0_tab["held_out_domain"]
    t0_tab.to_csv(OUT / "lodo_source_t0_summary.csv")

    fam_tab = (fam_df[fam_df["round"] == "all"]
               .pivot_table(index="domain", columns="setting", values="weighted_accuracy")
               .reindex(DOMAINS))
    fam_tab["drop"] = fam_tab["in_domain"] - fam_tab["held_out_domain"]
    fam_tab.to_csv(OUT / "lodo_family_summary.csv")

    traj = (src_df.groupby(["setting", "iteration"])["macro_f1"].mean().unstack())
    traj.to_csv(OUT / "lodo_source_trajectory_mean.csv")

    # ---- figure: grouped bars for T0 source macro-F1 and family accuracy
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, tab, title, ylab, chance in [
        (axes[0], t0_tab, "Source attribution (T0, 7 classes)", "Macro-F1", 1 / 7),
        (axes[1], fam_tab, "Paraphraser family (T1-T3, 4 classes)", "Weighted accuracy", 0.25),
    ]:
        x = np.arange(len(DOMAINS))
        ax.bar(x - 0.2, tab["in_domain"], 0.4, label="In-domain (all-domain model)")
        ax.bar(x + 0.2, tab["held_out_domain"], 0.4, label="Held-out domain")
        ax.axhline(chance, color="gray", ls="--", lw=1, label="Chance")
        ax.set_xticks(x, DOMAINS, rotation=30)
        ax.set_ylabel(ylab)
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Leave-one-domain-out generalization", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "lodo_generalization.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nT0 source macro-F1 (in-domain vs held-out domain):\n", t0_tab.round(3))
    print("\nFamily weighted accuracy (all rounds):\n", fam_tab.round(3))


# --------------------------------------------------------------------------- #
# Step 2: error analysis (confusion matrices)
# --------------------------------------------------------------------------- #
def step_confusion(df: pd.DataFrame):
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    labels = sorted(df["source"].unique())
    t0 = df[df["iteration"] == 0]
    rw = df[df["iteration"] > 0]
    src, _ = fit_source_model(t0[t0.split == "train"], t0[t0.split == "validation"], labels)
    fam, _ = fit_family_model(rw[rw.split == "train"], rw[rw.split == "validation"])

    test = df[df.split == "test"].copy()
    test["pred"] = src.predict(test[FEATURES])

    # Source confusion at T0 and pooled over all T1 rewrites.
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))
    panels = [("T0 (originals)", test[test.iteration == 0]),
              ("T1 (all configurations pooled)", test[test.iteration == 1]),
              ("T3 (all configurations pooled)", test[test.iteration == 3])]
    for ax, (title, sub) in zip(axes, panels):
        m = confusion_matrix(sub["source"], sub["pred"], labels=labels, normalize="true")
        pd.DataFrame(m, index=labels, columns=labels).to_csv(
            OUT / f"source_confusion_{title.split()[0]}.csv")
        sns.heatmap(m, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
        ax.set_title(title)
        ax.set_xlabel("Predicted source")
        ax.set_ylabel("True source")
    fig.tight_layout()
    fig.savefig(FIG / "source_confusion_t0_t1_t3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Predicted-source distribution after rewriting: where does the mass go?
    rows = []
    for cfg in CONFIGS:
        v1 = cfg
        sub = test[(test.configuration == cfg) & (test.iteration == 1)]
        dist = sub["pred"].value_counts(normalize=True).reindex(labels, fill_value=0)
        rows.append({"configuration": cfg, **dist.to_dict()})
    pd.DataFrame(rows).to_csv(OUT / "predicted_source_distribution_T1.csv", index=False)

    # Per-class recall T0 vs T1 (averaged over configurations).
    rec = []
    for lab in labels:
        for it in [0, 1]:
            sub = test[(test.iteration == it) & (test.source == lab)]
            rec.append({"source": lab, "iteration": it,
                        "recall": float((sub["pred"] == lab).mean())})
    pd.DataFrame(rec).pivot(index="source", columns="iteration", values="recall") \
        .to_csv(OUT / "source_recall_t0_vs_t1.csv")

    # Family confusion by round and for the two extreme configurations.
    ftest = test[test.iteration > 0].copy()
    ftest["pred"] = fam.predict(ftest[FEATURES])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, it in zip(axes, [1, 2, 3]):
        sub = ftest[ftest.iteration == it]
        m = confusion_matrix(sub["family"], sub["pred"], labels=FAMILIES,
                             sample_weight=sub["weight"], normalize="true")
        pd.DataFrame(m, index=FAMILIES, columns=FAMILIES).to_csv(
            OUT / f"family_confusion_T{it}.csv")
        sns.heatmap(m, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=FAMILIES, yticklabels=FAMILIES, ax=ax, cbar=False)
        ax.set_title(f"Paraphraser family, T{it}")
        ax.set_xlabel("Predicted family")
        ax.set_ylabel("True family")
    fig.tight_layout()
    fig.savefig(FIG / "family_confusion_by_round.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Which configuration is mistaken for which family (T3).
    sub = ftest[ftest.iteration == 3]
    tab = pd.crosstab(sub["configuration"], sub["pred"], normalize="index").reindex(CONFIGS)
    tab.to_csv(OUT / "family_prediction_by_configuration_T3.csv")
    print("[confusion] saved matrices and figures.")
    print("\nPer-class source recall, T0 vs T1:\n",
          pd.read_csv(OUT / "source_recall_t0_vs_t1.csv", index_col=0).round(3))


# --------------------------------------------------------------------------- #
# Step 3: Holm correction on the existing bootstrap intervals
# --------------------------------------------------------------------------- #
def _normal_p(z: float) -> float:
    return 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0))))


def holm(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def approx_p_from_ci(est, lo, hi):
    """Two-sided p-value for H0: effect = 0, from a 95% bootstrap interval.

    Uses a normal approximation, SE = (hi - lo) / (2 * 1.96). This is an
    approximation (the bootstrap replicates were not saved); report it as such.
    """
    se = np.maximum((hi - lo) / (2 * 1.96), 1e-12)
    return np.array([_normal_p(e / s) for e, s in zip(est, se)])


def step_holm():
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT / "experiments/update2"
    families = []

    # (a) RQ1 style-minus-semantic gap, median reference, T1-T3 x 7 configurations.
    rq1 = pd.read_csv(base / "rq1_style_content/heldout_relative_change_ci.csv")
    rq1 = rq1[rq1["reference_statistic"] == "median"].copy()
    rq1["p_approx"] = approx_p_from_ci(rq1["gap"], rq1["ci_low"], rq1["ci_high"])
    rq1["p_holm"] = holm(rq1["p_approx"].to_numpy())
    rq1["test"] = "RQ1 gap (style - content) > 0"
    rq1["label"] = rq1["configuration"] + " T" + rq1["iteration"].astype(str)
    families.append(rq1[["test", "label", "gap", "ci_low", "ci_high", "p_approx", "p_holm"]]
                    .rename(columns={"gap": "estimate"}))

    # (b) RQ2 source macro-F1 change from T0.
    ch = pd.read_csv(base / "source_attribution/test_macro_f1_change_from_t0.csv")
    ch = ch[ch["version_name"] != "original"].copy()
    ch["p_approx"] = approx_p_from_ci(ch["macro_f1_change_from_t0"], ch["change_low"], ch["change_high"])
    ch["p_holm"] = holm(ch["p_approx"].to_numpy())
    ch["test"] = "RQ2 macro-F1 change from T0"
    ch["label"] = ch["version_name"]
    families.append(ch[["test", "label", "macro_f1_change_from_t0", "change_low", "change_high",
                        "p_approx", "p_holm"]]
                    .rename(columns={"macro_f1_change_from_t0": "estimate",
                                     "change_low": "ci_low", "change_high": "ci_high"}))

    # (c) RQ2 gap above the independence reference at T3 only (the "no point of no return" claim).
    gb = pd.read_csv(base / "source_attribution/test_group_bootstrap_ci.csv")
    gb = gb[gb["iteration"] == 3].copy()
    gb["p_approx"] = approx_p_from_ci(gb["gap"], gb["gap_low"], gb["gap_high"])
    gb["p_holm"] = holm(gb["p_approx"].to_numpy())
    gb["test"] = "RQ2 T3 macro-F1 above independence reference"
    gb["label"] = gb["configuration"]
    families.append(gb[["test", "label", "gap", "gap_low", "gap_high", "p_approx", "p_holm"]]
                    .rename(columns={"gap": "estimate", "gap_low": "ci_low", "gap_high": "ci_high"}))

    # (d) RQ3 round-to-round changes.
    pc = pd.read_csv(base / "paraphraser_fingerprints/syntax_paired_comparisons.csv")
    pc["p_approx"] = approx_p_from_ci(pc["mean_change"], pc["ci_low"], pc["ci_high"])
    pc["p_holm"] = holm(pc["p_approx"].to_numpy())
    pc["test"] = "RQ3 round-to-round change"
    pc["label"] = pc["comparison"] + " / " + pc["metric"]
    families.append(pc[["test", "label", "mean_change", "ci_low", "ci_high", "p_approx", "p_holm"]]
                    .rename(columns={"mean_change": "estimate"}))

    out = pd.concat(families, ignore_index=True)
    out["significant_after_holm_0.05"] = out["p_holm"] < 0.05
    out.to_csv(OUT / "holm_corrected_tests.csv", index=False)
    summary = out.groupby("test").agg(n_tests=("label", "size"),
                                      n_significant=("significant_after_holm_0.05", "sum"))
    summary.to_csv(OUT / "holm_summary.csv")
    print("[holm] correction applied within each family of tests:\n", summary)


# --------------------------------------------------------------------------- #
# Step 4: character n-gram TF-IDF baseline (uses raw text)
# --------------------------------------------------------------------------- #
def step_tfidf(df: pd.DataFrame, max_family_train: int = 60000, max_features: int = 200000):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    data_root = ROOT.parent / "Ship_of_theseus_paraphrased_copus" / "paraphrased_datasets"
    if not data_root.is_dir():
        raise FileNotFoundError(f"Raw corpus not found at {data_root}")

    ids = df[IDENTITY + ["split", "configuration", "iteration", "family", "weight"]].copy()
    frames = []
    for dom in DOMAINS:
        raw = pd.read_csv(data_root / f"{dom}_paraphrased.csv", dtype=str,
                          keep_default_na=False, encoding="utf-8-sig",
                          usecols=["source", "key", "version_name", "text"])
        raw.insert(0, "domain", dom)
        frames.append(raw)
    raw = pd.concat(frames, ignore_index=True)
    data = ids.merge(raw, on=IDENTITY, how="inner", validate="one_to_one")
    assert len(data) == len(ids), "Raw text does not cover every feature row."
    labels = sorted(data["source"].unique())
    rng = np.random.default_rng(RANDOM_SEED)

    # ---- RQ2: source attribution from character 2-5 grams, T0 train only.
    t0 = data[data.iteration == 0]
    tr, va = t0[t0.split == "train"], t0[t0.split == "validation"]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                          max_features=max_features, sublinear_tf=True, dtype=np.float32)
    Xtr = vec.fit_transform(tr["text"])
    Xva = vec.transform(va["text"])
    best, best_s = None, -1.0
    for c in [0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=300,
                                 solver="saga", random_state=RANDOM_SEED)
        clf.fit(Xtr, tr["source"])
        s = f1_score(va["source"], clf.predict(Xva), labels=labels, average="macro", zero_division=0)
        print(f"[tfidf/source] C={c}: val macro-F1={s:.3f}")
        if s > best_s:
            best, best_s, best_c = clf, s, c
    te = data[data.split == "test"].copy()
    te["pred"] = best.predict(vec.transform(te["text"]))
    res = pd.DataFrame(source_rows(te, "pred", labels, {"model": "char_tfidf"}))
    res.to_csv(OUT / "tfidf_source_results.csv", index=False)
    print(res.pivot(index="configuration", columns="iteration", values="macro_f1").round(3))

    # ---- RQ3: paraphraser family from character n-grams (subsampled training set).
    rw = data[data.iteration > 0]
    ftr = rw[rw.split == "train"]
    ftr = ftr.sample(n=min(max_family_train, len(ftr)), random_state=RANDOM_SEED)
    fva = rw[rw.split == "validation"].sample(n=min(20000, (rw.split == "validation").sum()),
                                              random_state=RANDOM_SEED)
    fvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                           max_features=max_features, sublinear_tf=True, dtype=np.float32)
    Xf = fvec.fit_transform(ftr["text"])
    w = ftr["weight"].to_numpy()
    w = w / w.mean()
    best, best_s = None, -1.0
    for alpha in [1e-5, 1e-4]:
        clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=30, tol=1e-3,
                            random_state=RANDOM_SEED)
        clf.fit(Xf, ftr["family"], sample_weight=w)
        s = f1_score(fva["family"], clf.predict(fvec.transform(fva["text"])), labels=FAMILIES,
                     average="macro", sample_weight=fva["weight"], zero_division=0)
        print(f"[tfidf/family] alpha={alpha}: val weighted macro-F1={s:.3f}")
        if s > best_s:
            best, best_s = clf, s
    fte = te[te.iteration > 0].copy()
    fte["pred"] = best.predict(fvec.transform(fte["text"]))
    fres = pd.DataFrame(family_rows(fte, {"model": "char_tfidf"}))
    fres.to_csv(OUT / "tfidf_family_results.csv", index=False)
    print(fres.round(3))


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["lodo", "confusion", "holm", "tfidf", "all"],
                        default="all")
    args = parser.parse_args()

    if args.step in ("holm",):
        step_holm()
        return
    df = load_features()
    print(f"Loaded {len(df):,} feature rows; splits: {df.groupby('split').size().to_dict()}")
    if args.step in ("lodo", "all"):
        step_lodo(df)
    if args.step in ("confusion", "all"):
        step_confusion(df)
    if args.step in ("holm", "all"):
        step_holm()
    if args.step in ("tfidf", "all"):
        step_tfidf(df)


if __name__ == "__main__":
    main()
