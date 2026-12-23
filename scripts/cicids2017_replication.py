# =====================================================================================
# cicids2017_replication.py — second-dataset replication for the Discover Computing revision
# Same protocol as the CSE-CIC-IDS2018 study: source-file x 5-minute groups, coverage-aware
# 512-candidate split (64/16/20), training-only feature audit and preprocessing, per-class
# reservoir (<=30,000) + capped SMOTE, class-balanced validation reservoir (<=5,000/class),
# prevalence-preserving test sample (<=300,000), FT-Transformer + MLP/RF/LightGBM + XGBoost,
# 500-resample group bootstrap.  All protocol code is loaded from YOUR notebook.
#
# HOW TO RUN (fresh Google Colab session, T4 GPU — do NOT run the 2018 notebook first):
#   1. Get GeneratedLabelledFlows.zip from https://www.unb.ca/cic/datasets/ids-2017.html
#      (registration form; this is the version WITH Timestamp/IP columns — MachineLearningCSV.zip
#      will NOT work because it has no timestamps for grouping).
#   2. Upload to Colab (or Google Drive):  GeneratedLabelledFlows.zip, your notebook
#      CICIDS2018_FTTransformer.ipynb, and this script.  Edit the three paths below if needed.
#   3. In one cell:   %run -i /content/cicids2017_replication.py
#   4. It downloads cicids2017_replication.zip at the end — send it back.
# Runtime on a T4: ~5 min loading + ~1 min split search + ~15-25 min training/evaluation.
# =====================================================================================

DATA_ZIP = "/content/GeneratedLabelledFlows.zip"      # or a Google Drive path after drive.mount
DATA_DIR = "/content/cicids2017"                       # CSVs are extracted here (or put them here directly)
NOTEBOOK_PATH = "/content/CICIDS2018_FTTransformer.ipynb"
OUT_ROOT = "/content/cicids2017_replication"
TRAIN_RESERVOIR_PER_CLASS = 30_000
VALIDATION_RESERVOIR_PER_CLASS = 5_000
NATURAL_TEST_MAX_ROWS = 300_000
RUN_XGBOOST = True

import ast, json, re, sys, time, zipfile, traceback, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

for _pkg, _mod in (("imbalanced-learn", "imblearn"), ("lightgbm", "lightgbm"), ("joblib", "joblib")):
    try:
        __import__(_mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)

# ---------------- 1. load protocol definitions from the 2018 notebook ----------------
_CONSTANTS = {"RANDOM_SEED", "TRAIN_FRACTION", "VALIDATION_FRACTION", "TEST_FRACTION", "GROUP_TIME_FREQUENCY",
              "GROUP_SPLIT_RANDOM_SEED", "GROUP_SPLIT_CANDIDATES", "LEAKAGE_METADATA_COLUMNS",
              "NEAR_ZERO_NORMALIZED_VARIANCE", "CORRELATION_THRESHOLD", "SMOTE_TARGET_PER_CLASS",
              "SMOTE_MIN_REAL_SAMPLES", "DEFAULT_MAX_SYNTHETIC_TO_REAL", "SQL_INJECTION_MAX_SYNTHETIC_TO_REAL",
              "UNDER_SAMPLE_MAX_PER_CLASS", "RARE_CLASS_NAMES", "Q1_BOOTSTRAP_REPEATS", "FINAL_FEATURE_SET",
              "FINAL_BALANCING", "FT_HPARAMS", "MIN_SUPPORT_FOR_STABLE_CLASS_METRIC"}


def load_notebook_definitions(path, namespace):
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    source = "\n\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("!", "%")))
    tree = ast.parse(source)
    loaded, failed = [], []
    for node in tree.body:
        keep = isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            keep = bool(names & _CONSTANTS)
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            keep = False
        if not keep:
            continue
        try:
            exec(compile(ast.Module([node], []), "notebook", "exec"), namespace)
            loaded.append(getattr(node, "name", type(node).__name__))
        except Exception as error:
            failed.append(f"{getattr(node, 'name', type(node).__name__)}: {error}")
    return loaded, failed


import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXECUTION_PROFILE = "paper_q1"
MAX_EPOCHS, EARLY_STOPPING_PATIENCE, BATCH_SIZE = 40, 8, 1024   # paper_q1 profile
REQUIRE_GPU_FOR_TRAINING = True
_loaded, _failed = load_notebook_definitions(NOTEBOOK_PATH, globals())
ARTIFACT_DIR = Path(OUT_ROOT); TABLE_DIR = ARTIFACT_DIR / "tables"; MODEL_DIR = ARTIFACT_DIR / "models"; FIGURE_DIR = ARTIFACT_DIR / "figures"
for _d in (ARTIFACT_DIR, TABLE_DIR, MODEL_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
_missing = [n for n in ("choose_coverage_aware_group_split", "encode_and_preprocess", "balance_training_vectors",
                        "train_torch_classifier", "FTTransformerClassifier", "torch_probabilities",
                        "train_controlled_baselines", "loss_mode_for_strategy", "assert_group_isolation") if n not in globals()]
if _missing:
    raise RuntimeError(f"Could not load these definitions from the notebook: {_missing}. Load failures: {_failed[:10]}")
print(f"Loaded {len(_loaded)} definitions from the 2018 notebook ({len(_failed)} skipped).")
import matplotlib
from matplotlib import pyplot as plt
RESULTS, STATUS = {}, {}

# ===== Revision analysis library (pure numpy/pandas; no notebook globals) =====
import numpy as np
import pandas as pd


def confusion(y_true, y_pred, k):
    return np.bincount(np.asarray(y_true) * k + np.asarray(y_pred), minlength=k * k).reshape(k, k).astype(np.float64)


def scores_from_cm(cm):
    """Accuracy, complete-taxonomy Macro-F1, observed-support Macro-F1, Weighted-F1 (sklearn zero_division=0 semantics)."""
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    total = cm.sum()
    observed = support > 0
    return {
        "accuracy": tp.sum() / total if total else np.nan,
        "macro_f1": f1.mean(),
        "macro_f1_observed": f1[observed].mean() if observed.any() else np.nan,
        "weighted_f1": (f1 * support).sum() / support.sum() if support.sum() else np.nan,
    }, precision, recall, f1


def per_group_confusions(y_true, y_pred, groups, k, unique_groups):
    index = {g: i for i, g in enumerate(unique_groups)}
    gi = np.array([index[g] for g in groups])
    flat = (gi * k + np.asarray(y_true)) * k + np.asarray(y_pred)
    return np.bincount(flat, minlength=len(unique_groups) * k * k).reshape(len(unique_groups), k, k).astype(np.float64)


def paired_group_bootstrap(y_true, predictions: dict, groups, k, repeats=500, seed=943, reference="FT-Transformer"):
    """Same resampled groups for every model (paired). seed=RANDOM_SEED+901 reproduces the paper's FT intervals."""
    groups = np.asarray(groups).astype(str)
    unique_groups = np.asarray(pd.unique(groups))
    gcm = {m: per_group_confusions(y_true, p, groups, k, unique_groups) for m, p in predictions.items()}
    pos = {g: i for i, g in enumerate(unique_groups)}
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(repeats):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        counts = np.bincount([pos[g] for g in sampled], minlength=len(unique_groups)).astype(np.float64)
        for m, cms in gcm.items():
            s, *_ = scores_from_cm(np.tensordot(counts, cms, axes=1))
            rows.append({"repeat": r + 1, "model": m, **s})
    runs = pd.DataFrame(rows)
    metrics = ["accuracy", "macro_f1", "macro_f1_observed", "weighted_f1"]
    point = {m: scores_from_cm(confusion(y_true, p, k))[0] for m, p in predictions.items()}
    ci_rows = []
    for m in predictions:
        sub = runs[runs.model == m]
        for met in metrics:
            ci_rows.append({"model": m, "metric": met, "point_estimate": point[m][met],
                            "ci_2.5": sub[met].quantile(0.025), "ci_97.5": sub[met].quantile(0.975)})
    diff_rows = []
    ref = runs[runs.model == reference].set_index("repeat")
    for m in predictions:
        if m == reference:
            continue
        other = runs[runs.model == m].set_index("repeat")
        for met in metrics:
            d = ref[met] - other[met]
            diff_rows.append({"comparison": f"{reference} minus {m}", "metric": met,
                              "point_difference": point[reference][met] - point[m][met],
                              "ci_2.5": d.quantile(0.025), "ci_97.5": d.quantile(0.975),
                              "share_resamples_difference_le_0": float((d <= 0).mean())})
    return runs, pd.DataFrame(ci_rows), pd.DataFrame(diff_rows)


def prevalence_adjusted_scores(y_val, pred_val, k, natural_counts):
    """Re-weight each true-class row of the validation confusion matrix to the natural validation prevalence."""
    cm = confusion(y_val, pred_val, k)
    support = cm.sum(axis=1)
    natural = np.asarray(natural_counts, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = np.where(support[:, None] > 0, cm / support[:, None], 0.0)
    adjusted = rates * natural[:, None]
    raw_s, raw_p, raw_r, raw_f = scores_from_cm(cm)
    adj_s, adj_p, adj_r, adj_f = scores_from_cm(adjusted)
    per_class = pd.DataFrame({"reservoir_support": support, "natural_support": natural,
                              "f1_balanced_validation": raw_f, "precision_balanced_validation": raw_p,
                              "f1_prevalence_adjusted": adj_f, "precision_prevalence_adjusted": adj_p,
                              "recall": adj_r})
    summary = pd.DataFrame([{"version": "class-balanced validation reservoir", **raw_s},
                            {"version": "prevalence-adjusted validation", **adj_s}])
    return summary, per_class


def demote_class(probabilities, class_index, tau):
    """Predict class_index only when its probability >= tau; otherwise fall back to the next most likely class."""
    pred = probabilities.argmax(axis=1)
    mask = (pred == class_index) & (probabilities[:, class_index] < tau)
    if mask.any():
        alt = probabilities[mask].copy()
        alt[:, class_index] = -np.inf
        pred[mask] = alt.argmax(axis=1)
    return pred


def threshold_for_recall(p_class_val, is_class_val, pred_is_class_val, target_recall):
    """Largest tau keeping validation recall >= target (recall is prevalence-independent)."""
    n = is_class_val.sum()
    candidates = np.sort(p_class_val[is_class_val & pred_is_class_val])[::-1]
    best = 0.0
    for tau in candidates:
        recall = ((p_class_val >= tau) & is_class_val & pred_is_class_val).sum() / n
        if recall >= target_recall:
            best = float(tau)
            break
    return best


def threshold_table(p_val, y_val, p_test, y_test, class_index, benign_index, k, targets=(None, 0.9, 0.8, 0.5),
                    flows_per_day=10_000_000):
    pred_val = p_val.argmax(axis=1)
    is_c = y_val == class_index
    rows = []
    benign_share = float((y_test == benign_index).mean())
    n_benign = int((y_test == benign_index).sum())
    for target in targets:
        if target is None:
            tau = 0.0
        else:
            tau = threshold_for_recall(p_val[:, class_index], is_c, pred_val == class_index, target)
        pv = demote_class(p_val, class_index, tau)
        pt = demote_class(p_test, class_index, tau)
        cm = confusion(y_test, pt, k)
        s, prec, rec, f1 = scores_from_cm(cm)
        fp_benign = cm[benign_index, class_index]
        fp_rate = fp_benign / n_benign if n_benign else np.nan
        rows.append({
            "operating_point": "argmax (paper)" if target is None else f"validation recall >= {target}",
            "tau": tau,
            "validation_recall": ((pv == class_index) & is_c).sum() / max(is_c.sum(), 1),
            "holdout_precision": prec[class_index], "holdout_recall": rec[class_index], "holdout_f1": f1[class_index],
            "benign_flows_predicted_as_class": int(fp_benign),
            "fp_per_100k_benign": 1e5 * fp_rate,
            f"false_alerts_per_day_at_{flows_per_day:,}_flows": fp_rate * benign_share * flows_per_day,
            "holdout_macro_f1": s["macro_f1"], "holdout_macro_f1_observed": s["macro_f1_observed"],
            "holdout_accuracy": s["accuracy"],
        })
    return pd.DataFrame(rows)


def ks_statistic(a, b):
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    a = np.sort(np.asarray(a, dtype=np.float64)); b = np.sort(np.asarray(b, dtype=np.float64))
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a) - np.searchsorted(b, grid, side="right") / len(b))))


# ---------------- 2. read CIC-IDS2017 (TrafficLabelling / GeneratedLabelledFlows) ----------------
LABEL_RULES = [  # (pattern on normalised raw label, canonical name; 2018 names where the attack is the same)
    (r"^benign$", "Benign"), (r"hulk", "DoS-Hulk"), (r"goldeneye", "DoS-GoldenEye"), (r"slowloris", "DoS-Slowloris"),
    (r"slowhttptest", "DoS-SlowHTTPTest"), (r"^ddos", "DDoS"), (r"portscan", "PortScan"), (r"ftp.?patator", "FTP-BruteForce"),
    (r"ssh.?patator", "SSH-Bruteforce"), (r"^bot", "Bot"), (r"web attack.*brute", "Brute Force-Web"),
    (r"web attack.*xss", "Brute Force-XSS"), (r"web attack.*sql", "SQL Injection"), (r"infilt", "Infiltration"),
    (r"heartbleed", "Heartbleed"),
]
META_RENAME = {"Source IP": "Src IP", "Destination IP": "Dst IP", "Source Port": "Src Port", "Destination Port": "Dst Port"}


def canonical_label(value):
    text = re.sub(r"[^a-z0-9 ]+", " ", str(value).lower())
    text = re.sub(r"\s+", " ", text).strip()
    if not text or text == "nan":
        return None
    for pattern, name in LABEL_RULES:
        if re.search(pattern, text):
            return name
    return None


def five_minute_bucket(timestamps):
    parts = timestamps.astype("string").str.extract(r"(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{1,2}):(\d{2})")
    ok = parts.notna().all(axis=1)
    minute = pd.to_numeric(parts[4], errors="coerce")
    bucket = (parts[0].str.zfill(2) + "/" + parts[1].str.zfill(2) + "/" + parts[2] + " "
              + parts[3].str.zfill(2) + ":" + (minute // 5 * 5).astype("Int64").astype("string").str.zfill(2))
    return bucket.where(ok, "unparsed")


def read_cicids2017():
    data_dir = Path(DATA_DIR)
    if not list(data_dir.rglob("*.csv")):
        if not Path(DATA_ZIP).exists():
            raise FileNotFoundError(f"No CSVs in {DATA_DIR} and no zip at {DATA_ZIP}.")
        data_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(DATA_ZIP) as z:
            z.extractall(data_dir)
    files = sorted(p for p in data_dir.rglob("*.csv") if not p.name.startswith("._"))
    frames, inventory = [], []
    for path in files:
        frame = pd.read_csv(path, encoding="latin-1", low_memory=False)
        frame.columns = [str(c).strip() for c in frame.columns]
        frame = frame.rename(columns=META_RENAME)
        if "Timestamp" not in frame.columns or "Label" not in frame.columns:
            raise RuntimeError(f"{path.name} has no Timestamp/Label column. Use GeneratedLabelledFlows.zip "
                               "(TrafficLabelling CSVs), not MachineLearningCSV.zip.")
        raw_rows = len(frame)
        frame["Label"] = frame["Label"].map(canonical_label)
        frame = frame.dropna(subset=["Label"]).copy()
        frame["__source_file"] = path.name
        frame["__group_id"] = path.name + "|" + five_minute_bucket(frame["Timestamp"])
        for column in frame.columns:
            if column not in LEAKAGE_METADATA_COLUMNS and column != "Label":
                frame[column] = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
        inventory.append({"file": path.name, "raw_rows": raw_rows, "labelled_rows": len(frame),
                          "groups": frame["__group_id"].nunique(), "unparsed_timestamps": int((frame["__group_id"].str.endswith("unparsed")).sum())})
        frames.append(frame)
        print(f"read {path.name}: {len(frame):,} labelled flows", flush=True)
    data = pd.concat(frames, ignore_index=True)
    return data, pd.DataFrame(inventory)


def per_class_sample(frame, cap, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for label, idx in frame.groupby("Label").indices.items():
        take = idx if len(idx) <= cap else rng.choice(idx, size=cap, replace=False)
        parts.append(frame.iloc[np.sort(take)])
    return pd.concat(parts).reset_index(drop=True)


def run():
    t0 = time.perf_counter()
    data, inventory = read_cicids2017()
    inventory.to_csv(TABLE_DIR / "c17_file_inventory.csv", index=False)
    data["__group_id"] = data["__group_id"].astype(str)
    group_label_counts = (data.groupby(["__group_id", "Label"]).size().rename("rows").reset_index()
                          .rename(columns={"__group_id": "group_id", "Label": "label"}))
    assignment, coverage = choose_coverage_aware_group_split(group_label_counts)
    coverage.to_csv(TABLE_DIR / "c17_split_coverage.csv", index=False)
    lookup = dict(zip(assignment["group_id"], assignment["partition"]))
    data["__partition"] = data["__group_id"].map(lookup)
    parts = {p: data[data["__partition"] == p].drop(columns="__partition") for p in ("train", "validation", "test")}
    assert_group_isolation(parts)
    raw_counts = (data.groupby(["__partition", "Label"]).size().rename("raw_count").reset_index()
                  .rename(columns={"__partition": "partition", "Label": "label"}))
    raw_counts.to_csv(TABLE_DIR / "c17_raw_partition_class_counts.csv", index=False)
    print(coverage[["label", "train", "validation", "test", "available_groups", "test_groups"]].to_string(), flush=True)

    train_res = per_class_sample(parts["train"], TRAIN_RESERVOIR_PER_CLASS, RANDOM_SEED + 11)
    val_res = per_class_sample(parts["validation"], VALIDATION_RESERVOIR_PER_CLASS, RANDOM_SEED + 12)
    test = parts["test"]
    if NATURAL_TEST_MAX_ROWS and len(test) > NATURAL_TEST_MAX_ROWS:
        test = test.sample(n=NATURAL_TEST_MAX_ROWS, random_state=RANDOM_SEED + 14)
    test = test.reset_index(drop=True)
    natural_val = parts["validation"]["Label"].value_counts()
    del data, parts
    prepared = encode_and_preprocess(train_res, val_res, test, FINAL_FEATURE_SET, artifact_stem="c17")
    LE = prepared["label_encoder"]; names = list(LE.classes_); K = len(names)
    Xv, yv, Xt, yt = prepared["X_validation"], np.asarray(prepared["y_validation"]), prepared["X_test"], np.asarray(prepared["y_test"])
    groups = prepared["test_frame"]["__group_id"].astype(str).to_numpy()
    Xb, yb, balance_report = balance_training_vectors(prepared["X_train"], prepared["y_train"], FINAL_BALANCING, LE)
    balance_report.to_csv(TABLE_DIR / "c17_balancing_audit.csv", index=False)
    summary = pd.DataFrame([{"flows_total": int(raw_counts["raw_count"].sum()), "classes": K, "groups": len(lookup),
                             "test_groups": int(pd.Series(groups).nunique()), "features_model": len(prepared["feature_columns"]),
                             "train_reservoir_rows": len(train_res), "training_rows_after_smote": len(yb),
                             "validation_reservoir_rows": len(val_res), "test_sample_rows": len(test)}])
    summary.to_csv(TABLE_DIR / "c17_dataset_summary.csv", index=False)
    RESULTS["dataset_summary"] = summary.to_dict(orient="records")[0]

    torch.manual_seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    model, history, audit = train_torch_classifier(
        FTTransformerClassifier(n_features=Xb.shape[1], n_classes=K), Xb, yb, Xv, yv,
        loss_mode=loss_mode_for_strategy(FINAL_BALANCING), max_epochs=MAX_EPOCHS)
    probs = {"FT-Transformer": torch_probabilities(model, Xt)}
    val_probs = {"FT-Transformer": torch_probabilities(model, Xv)}
    pd.DataFrame(history).to_csv(TABLE_DIR / "c17_ft_training_history.csv", index=False)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "feature_columns": prepared["feature_columns"], "class_names": names}, MODEL_DIR / "c17_fttransformer.pt")
    baseline_results, baseline_probs = train_controlled_baselines(Xb, yb, Xv, yv, Xt, yt, K)
    probs.update({k: np.asarray(v) for k, v in baseline_probs.items()})
    if RUN_XGBOOST:
        try:
            from xgboost import XGBClassifier
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xgboost"], check=True)
            from xgboost import XGBClassifier
        params = dict(objective="multi:softprob", num_class=K, n_estimators=800, learning_rate=0.05, max_depth=8,
                      subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                      early_stopping_rounds=50, random_state=RANDOM_SEED)
        try:
            xgb = XGBClassifier(device="cuda", **params).fit(Xb, yb, eval_set=[(Xv, yv)], verbose=False)
        except Exception:
            xgb = XGBClassifier(n_jobs=-1, **params).fit(Xb, yb, eval_set=[(Xv, yv)], verbose=False)
        probs["XGBoost"] = xgb.predict_proba(Xt)

    rare = [names.index(c) for c in RARE_CLASS_NAMES if c in names]
    rows = []
    for name, p in probs.items():
        s, prec, rec, f1 = scores_from_cm(confusion(yt, p.argmax(axis=1), K))
        rows.append({"model": name, **s, "rare_class_mean_f1": float(np.mean(f1[rare])) if rare else np.nan})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(TABLE_DIR / "c17_model_metrics.csv", index=False)
    print(metrics.round(4).to_string(), flush=True)
    RESULTS["model_metrics"] = metrics.round(4).to_dict(orient="records")

    cm = confusion(yt, probs["FT-Transformer"].argmax(axis=1), K)
    s, prec, rec, f1 = scores_from_cm(cm)
    test_groups = pd.DataFrame({"label": LE.inverse_transform(yt), "g": groups}).groupby("label")["g"].nunique()
    per_class = pd.DataFrame({"label": names, "precision": prec, "recall": rec, "f1": f1, "support": cm.sum(axis=1).astype(int),
                              "test_groups": [int(test_groups.get(n, 0)) for n in names]})
    per_class.to_csv(TABLE_DIR / "c17_ft_per_class_metrics.csv", index=False)
    pd.DataFrame(cm.astype(int), index=names, columns=names).to_csv(TABLE_DIR / "c17_ft_confusion_matrix.csv")
    print(per_class.round(4).to_string(), flush=True)
    RESULTS["ft_per_class"] = per_class.round(4).to_dict(orient="records")

    preds = {m: p.argmax(axis=1) for m, p in probs.items()}
    runs, ci, diff = paired_group_bootstrap(yt, preds, groups, K, repeats=Q1_BOOTSTRAP_REPEATS, seed=RANDOM_SEED + 901)
    ci.to_csv(TABLE_DIR / "c17_bootstrap_95ci.csv", index=False)
    diff.to_csv(TABLE_DIR / "c17_paired_differences_vs_ft.csv", index=False)
    RESULTS["bootstrap_ci"] = ci.round(4).to_dict(orient="records")
    RESULTS["paired_differences"] = diff.round(4).to_dict(orient="records")
    print(diff.round(4).to_string(), flush=True)

    natural = np.array([float(natural_val.get(c, 0)) for c in names])
    pa, _ = prevalence_adjusted_scores(yv, val_probs["FT-Transformer"].argmax(axis=1), K, natural)
    pa.to_csv(TABLE_DIR / "c17_prevalence_adjusted_validation.csv", index=False)
    RESULTS["prevalence_adjusted_validation"] = pa.round(4).to_dict(orient="records")

    rowsum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rowsum, out=np.zeros_like(cm), where=rowsum > 0)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K), names, rotation=90, fontsize=7); ax.set_yticks(range(K), names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("CIC-IDS2017: FT-Transformer row-normalised confusion matrix (group-held-out test)")
    fig.colorbar(im, ax=ax, fraction=0.046); plt.tight_layout()
    plt.savefig(FIGURE_DIR / "c17_ft_confusion_matrix_normalized.png", dpi=300); plt.close("all")
    RESULTS["elapsed_minutes"] = round((time.perf_counter() - t0) / 60, 1)


try:
    run()
    STATUS["run"] = "ok"
except Exception:
    STATUS["run"] = "FAILED"
    (ARTIFACT_DIR / "errors.txt").write_text(traceback.format_exc(), encoding="utf-8")
    traceback.print_exc()
with open(ARTIFACT_DIR / "c17_results_summary.json", "w", encoding="utf-8") as fh:
    json.dump({"status": STATUS, "results": RESULTS, "notebook_definitions_skipped": _failed}, fh, indent=2, default=float)
_zip = Path(OUT_ROOT).with_suffix(".zip")
with zipfile.ZipFile(_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in Path(OUT_ROOT).rglob("*"):
        if f.is_file() and f.suffix not in {".pt", ".joblib"}:
            z.write(f, f.relative_to(Path(OUT_ROOT).parent))
print(f"STATUS: {STATUS}.  Saved {_zip} — send this file back.")
try:
    from google.colab import files
    files.download(str(_zip))
except Exception:
    pass
