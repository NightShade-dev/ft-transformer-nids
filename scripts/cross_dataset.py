# =====================================================================================
# cross_dataset.py — Discover Computing revision (fd52bebb): cross-dataset generalization test
# Models trained on CSE-CIC-IDS2018 exactly as in the paper (FT-Transformer = the paper's final model;
# Random Forest and XGBoost retrained with the paper's settings and seed 42) are applied WITHOUT any
# retraining, re-fitting or threshold change to CIC-IDS2017. The 2018 training-only preprocessor
# (median imputer + standard scaler) is applied as fitted. Only classes present in both taxonomies are
# evaluated (13 classes; PortScan and Heartbleed have no 2018 counterpart and are excluded).
#
# HOW TO RUN (Google Colab, T4 GPU) — same as seed_repeats.py:
#   1. Open the ORIGINAL notebook CICIDS2018_FTTransformer.ipynb.
#   2. In the flags cell set RUN_VALIDATION_ABLATION = False (keep EXECUTION_PROFILE = "paper_q1").
#   3. Upload this file to /content/cross_dataset.py and GeneratedLabelledFlows.zip (the CIC-IDS2017
#      file you used for the replication) to /content/ — or edit DATA_ZIP to a Google Drive path.
#   4. Runtime -> Run all. When the notebook has finished, add ONE cell at the end:
#          %run -i /content/cross_dataset.py
#   5. Download artifacts/cross_dataset.zip (offered automatically) and send it back.
# Extra runtime after the notebook: about 10-15 minutes on a T4.
# =====================================================================================
DATA_ZIP = "/content/GeneratedLabelledFlows.zip"
DATA_DIR = "/content/cicids2017"
EVAL_MAX_ROWS = 300_000          # uniform (prevalence-preserving) sample of the shared-class 2017 flows
SAMPLE_SEED = 2017
MAX_UNMATCHED_FEATURES = 3       # stop if more model features than this cannot be found in CIC-IDS2017

import re, time, json as _json, zipfile, traceback, subprocess as _sp, sys as _sys
from pathlib import Path as _Path
import numpy as np
import pandas as pd

if globals().get("prepared_final") is None or globals().get("final_model") is None or globals().get("X_train_final") is None:
    raise RuntimeError(
        "The notebook's trained model and data are not in this session (prepared_final / final_model is None). "
        "Run the ORIGINAL notebook to the end in THIS runtime first (Runtime -> Run all), then run this script "
        "in a new cell at the bottom. If the runtime was restarted, the notebook has to be run again.")

OUT = _Path(ARTIFACT_DIR) / "cross_dataset"
OUT.mkdir(parents=True, exist_ok=True)
STATUS, RESULTS = {}, {}

# ---------------- metric helpers (identical to the other revision scripts) ----------------
def confusion(y_true, y_pred, k):
    return np.bincount(np.asarray(y_true) * k + np.asarray(y_pred), minlength=k * k).reshape(k, k).astype(np.float64)


def scores_from_cm(cm):
    tp = np.diag(cm); support = cm.sum(axis=1); predicted = cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    total = cm.sum(); observed = support > 0
    return {"accuracy": tp.sum() / total if total else np.nan,
            "macro_f1_observed": f1[observed].mean() if observed.any() else np.nan,
            "weighted_f1": (f1 * support).sum() / support.sum() if support.sum() else np.nan}, precision, recall, f1


def binary_scores(cm, benign):
    """Attack-vs-benign view of a multiclass confusion matrix (any attack label counts as an alert)."""
    tn = cm[benign, benign]; fp = cm[benign].sum() - tn
    attack_rows = np.delete(cm, benign, axis=0)
    fn = attack_rows[:, benign].sum(); tp = attack_rows.sum() - fn
    dr = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    return {"detection_rate": dr, "benign_false_positive_rate": fpr, "alert_precision": prec,
            "binary_f1": 2 * prec * dr / (prec + dr) if prec + dr else np.nan,
            "balanced_accuracy": (dr + (1 - fpr)) / 2}


def group_bootstrap(y_true, predictions, groups, k, benign, repeats=500, seed=943, reference="FT-Transformer"):
    groups = np.asarray(groups).astype(str); ug = np.asarray(pd.unique(groups))
    gi = pd.Series(np.arange(len(ug)), index=ug).loc[groups].to_numpy()
    gcm = {m: np.bincount((gi * k + y_true) * k + p, minlength=len(ug) * k * k).reshape(len(ug), k, k).astype(np.float64)
           for m, p in predictions.items()}
    rng = np.random.default_rng(seed); rows = []
    for r in range(repeats):
        counts = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(np.float64)
        for m, cms in gcm.items():
            cm = np.tensordot(counts, cms, axes=1)
            rows.append({"repeat": r, "model": m, **scores_from_cm(cm)[0], **binary_scores(cm, benign)})
    runs = pd.DataFrame(rows); mets = [c for c in runs.columns if c not in ("repeat", "model")]
    ci = [{"model": m, "metric": x, "ci_2.5": runs.loc[runs.model == m, x].quantile(.025),
           "ci_97.5": runs.loc[runs.model == m, x].quantile(.975)} for m in predictions for x in mets]
    ref = runs[runs.model == reference].set_index("repeat"); diffs = []
    for m in predictions:
        if m == reference:
            continue
        d_all = ref[mets] - runs[runs.model == m].set_index("repeat")[mets]
        for x in mets:
            d = d_all[x]
            diffs.append({"comparison": f"{reference} minus {m}", "metric": x, "ci_2.5": d.quantile(.025),
                          "ci_97.5": d.quantile(.975), "share_resamples_difference_le_0": float((d <= 0).mean())})
    return pd.DataFrame(ci), pd.DataFrame(diffs)


# ---------------- CIC-IDS2017 reading: labels and feature names mapped to the 2018 schema ----------------
LABEL_RULES = [  # same rules as cicids2017_replication.py; DDoS (LOIC, HTTP flood) -> 2018 DDoS-LOIC-HTTP
    (r"^benign$", "Benign"), (r"hulk", "DoS-Hulk"), (r"goldeneye", "DoS-GoldenEye"), (r"slowloris", "DoS-Slowloris"),
    (r"slowhttptest", "DoS-SlowHTTPTest"), (r"^ddos", "DDoS-LOIC-HTTP"), (r"portscan", None), (r"ftp.?patator", "FTP-BruteForce"),
    (r"ssh.?patator", "SSH-Bruteforce"), (r"^bot", "Bot"), (r"web attack.*brute", "Brute Force-Web"),
    (r"web attack.*xss", "Brute Force-XSS"), (r"web attack.*sql", "SQL Injection"), (r"infilt", "Infiltration"),
    (r"heartbleed", None),
]
NAME_2018_TO_2017 = {
    "Src Port": "Source Port", "Dst Port": "Destination Port", "Protocol": "Protocol", "Flow Duration": "Flow Duration",
    "Tot Fwd Pkts": "Total Fwd Packets", "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets", "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max", "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean", "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max", "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean", "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s", "Flow Pkts/s": "Flow Packets/s",
    "Flow IAT Mean": "Flow IAT Mean", "Flow IAT Std": "Flow IAT Std", "Flow IAT Max": "Flow IAT Max", "Flow IAT Min": "Flow IAT Min",
    "Fwd IAT Tot": "Fwd IAT Total", "Fwd IAT Mean": "Fwd IAT Mean", "Fwd IAT Std": "Fwd IAT Std",
    "Fwd IAT Max": "Fwd IAT Max", "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Tot": "Bwd IAT Total", "Bwd IAT Mean": "Bwd IAT Mean", "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max", "Bwd IAT Min": "Bwd IAT Min",
    "Fwd PSH Flags": "Fwd PSH Flags", "Bwd PSH Flags": "Bwd PSH Flags", "Fwd URG Flags": "Fwd URG Flags", "Bwd URG Flags": "Bwd URG Flags",
    "Fwd Header Len": "Fwd Header Length", "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s", "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Min Packet Length", "Pkt Len Max": "Max Packet Length", "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std", "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count", "SYN Flag Cnt": "SYN Flag Count", "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count", "ACK Flag Cnt": "ACK Flag Count", "URG Flag Cnt": "URG Flag Count",
    "CWE Flag Count": "CWE Flag Count", "ECE Flag Cnt": "ECE Flag Count", "Down/Up Ratio": "Down/Up Ratio",
    "Pkt Size Avg": "Average Packet Size", "Fwd Seg Size Avg": "Avg Fwd Segment Size", "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Fwd Byts/b Avg": "Fwd Avg Bytes/Bulk", "Fwd Pkts/b Avg": "Fwd Avg Packets/Bulk", "Fwd Blk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Byts/b Avg": "Bwd Avg Bytes/Bulk", "Bwd Pkts/b Avg": "Bwd Avg Packets/Bulk", "Bwd Blk Rate Avg": "Bwd Avg Bulk Rate",
    "Subflow Fwd Pkts": "Subflow Fwd Packets", "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets", "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward", "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd", "Fwd Seg Size Min": "min_seg_size_forward",
    "Active Mean": "Active Mean", "Active Std": "Active Std", "Active Max": "Active Max", "Active Min": "Active Min",
    "Idle Mean": "Idle Mean", "Idle Std": "Idle Std", "Idle Max": "Idle Max", "Idle Min": "Idle Min",
}


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def label_2017(value):
    text = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(value).lower())).strip()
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


def read_2017(feature_columns):
    data_dir = _Path(DATA_DIR)
    if not list(data_dir.rglob("*.csv")):
        if not _Path(DATA_ZIP).exists():
            raise FileNotFoundError(f"No CSVs in {DATA_DIR} and no zip at {DATA_ZIP}. Upload GeneratedLabelledFlows.zip.")
        data_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(DATA_ZIP) as z:
            z.extractall(data_dir)
    files = sorted(p for p in data_dir.rglob("*.csv") if not p.name.startswith("._"))
    mapping, unmatched, frames, inventory = None, [], [], []
    for path in files:
        raw = pd.read_csv(path, encoding="latin-1", low_memory=False)
        raw.columns = [str(c).strip() for c in raw.columns]
        raw = raw.loc[:, ~pd.Index(raw.columns).duplicated()]          # drops the duplicated 'Fwd Header Length.1'
        if "Label" not in raw.columns or "Timestamp" not in raw.columns:
            raise RuntimeError(f"{path.name}: no Label/Timestamp column. Use GeneratedLabelledFlows.zip (TrafficLabelling).")
        if mapping is None:
            lookup = {_norm(c): c for c in raw.columns}
            mapping = {}
            for feat in feature_columns:
                src = NAME_2018_TO_2017.get(feat, feat)
                col = src if src in raw.columns else lookup.get(_norm(src)) or lookup.get(_norm(feat))
                if col is None:
                    unmatched.append(feat)
                else:
                    mapping[feat] = col
        labels = raw["Label"].map(label_2017)
        keep = labels.notna()
        frame = pd.DataFrame({feat: pd.to_numeric(raw.loc[keep, col], errors="coerce") for feat, col in mapping.items()})
        for feat in unmatched:
            frame[feat] = np.nan                                       # imputed with the 2018 training median
        frame = frame[feature_columns].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        frame["Label"] = labels[keep].to_numpy()
        frame["__group_id"] = (path.name + "|" + five_minute_bucket(raw.loc[keep, "Timestamp"])).to_numpy()
        inventory.append({"file": path.name, "rows": len(raw), "shared_class_rows": int(keep.sum())})
        frames.append(frame)
        print(f"read {path.name}: {int(keep.sum()):,} flows in shared classes", flush=True)
        del raw
    data = pd.concat(frames, ignore_index=True)
    feature_map = pd.DataFrame([{"feature_2018": f, "column_2017": mapping.get(f, "NOT FOUND (imputed with 2018 median)")}
                                for f in feature_columns])
    return data, pd.DataFrame(inventory), feature_map, unmatched


def _xgb_class():
    try:
        from xgboost import XGBClassifier
    except ImportError:
        _sp.run([_sys.executable, "-m", "pip", "install", "-q", "xgboost"], check=True)
        from xgboost import XGBClassifier
    return XGBClassifier


def run():
    t0 = time.perf_counter()
    LE = prepared_final["label_encoder"]; names = list(LE.classes_); K = len(names)
    feats = list(prepared_final["feature_columns"]); pre = prepared_final["preprocessor"]
    benign = names.index("Benign")
    X_VAL, Y_VAL = prepared_final["X_validation"], np.asarray(prepared_final["y_validation"])
    X_TEST18 = prepared_final["X_test"]

    # sanity: the stored preprocessor reproduces the paper's 2018 test vectors
    chk = pre.transform(prepared_final["test_frame"][feats].iloc[:2000]).astype(np.float32)
    STATUS["preprocessor_reproduces_2018_test"] = bool(np.allclose(chk, X_TEST18[:2000], atol=1e-4))

    data, inventory, feature_map, unmatched = read_2017(feats)
    inventory.to_csv(OUT / "cd_2017_file_inventory.csv", index=False)
    feature_map.to_csv(OUT / "cd_feature_mapping.csv", index=False)
    RESULTS["unmatched_features"] = unmatched
    if len(unmatched) > MAX_UNMATCHED_FEATURES:
        raise RuntimeError(f"{len(unmatched)} model features not found in CIC-IDS2017: {unmatched}. Send cd_feature_mapping.csv back.")
    full_counts = data["Label"].value_counts()
    if EVAL_MAX_ROWS and len(data) > EVAL_MAX_ROWS:
        data = data.sample(n=EVAL_MAX_ROWS, random_state=SAMPLE_SEED).reset_index(drop=True)
    yt = LE.transform(data["Label"]); groups = data["__group_id"].astype(str).to_numpy()
    Xt = pre.transform(data[feats]).astype(np.float32)
    counts = pd.DataFrame({"label": full_counts.index, "flows_all_2017": full_counts.values})
    counts["flows_evaluated"] = counts["label"].map(data["Label"].value_counts()).fillna(0).astype(int)
    counts["groups_evaluated"] = counts["label"].map(data.groupby("Label")["__group_id"].nunique()).fillna(0).astype(int)
    counts.to_csv(OUT / "cd_class_counts.csv", index=False)
    print(counts.to_string(), flush=True)
    del data

    # ---- models trained on CSE-CIC-IDS2018 (paper settings, seed 42) ----
    reset_random_seed(RANDOM_SEED)
    probs = {"FT-Transformer": torch_probabilities(final_model, Xt)}
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_SEED,
                                class_weight=None).fit(X_train_final, y_train_final)
    if "Random Forest" in controlled_baseline_probabilities:
        STATUS["rf_matches_paper_holdout_predictions"] = float(
            (rf.predict_proba(X_TEST18).argmax(1) == np.asarray(controlled_baseline_probabilities["Random Forest"]).argmax(1)).mean())
    probs["Random Forest"] = rf.predict_proba(Xt); del rf
    XGB = _xgb_class()
    params = dict(objective="multi:softprob", num_class=K, n_estimators=800, learning_rate=0.05, max_depth=8,
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                  early_stopping_rounds=50, random_state=RANDOM_SEED)
    try:
        xgb = XGB(device="cuda", **params).fit(X_train_final, y_train_final, eval_set=[(X_VAL, Y_VAL)], verbose=False)
    except Exception:
        xgb = XGB(n_jobs=-1, **params).fit(X_train_final, y_train_final, eval_set=[(X_VAL, Y_VAL)], verbose=False)
    probs["XGBoost"] = xgb.predict_proba(Xt); del xgb

    preds = {m: np.asarray(p).argmax(axis=1) for m, p in probs.items()}
    rows, per_class = [], []
    for m, p in preds.items():
        cm = confusion(yt, p, K)
        s, prec, rec, f1 = scores_from_cm(cm)
        rows.append({"model": m, **s, **binary_scores(cm, benign)})
        for i, n in enumerate(names):
            if cm[i].sum() > 0:
                top = int(np.argmax(np.where(np.arange(K) == i, -1, cm[i])))
                per_class.append({"model": m, "label": n, "support": int(cm[i].sum()), "precision": prec[i], "recall": rec[i],
                                  "f1": f1[i], "share_predicted_benign": cm[i, benign] / cm[i].sum(),
                                  "most_common_wrong_label": names[top], "share_most_common_wrong": cm[i, top] / cm[i].sum()})
        pd.DataFrame(cm.astype(int), index=names, columns=names).to_csv(OUT / f"cd_confusion_{m.replace(' ', '_')}.csv")
    metrics = pd.DataFrame(rows); metrics.to_csv(OUT / "cd_model_metrics.csv", index=False)
    pc = pd.DataFrame(per_class); pc.to_csv(OUT / "cd_per_class.csv", index=False)
    print(metrics.round(4).to_string(), flush=True)
    print(pc[pc.model == "FT-Transformer"].round(4).to_string(), flush=True)
    RESULTS["model_metrics"] = metrics.round(4).to_dict(orient="records")

    ci, diff = group_bootstrap(yt, preds, groups, K, benign, repeats=Q1_BOOTSTRAP_REPEATS, seed=943)
    ci.to_csv(OUT / "cd_bootstrap_95ci.csv", index=False); diff.to_csv(OUT / "cd_paired_differences_vs_ft.csv", index=False)
    print(diff[diff.metric.isin(["macro_f1_observed", "accuracy", "detection_rate", "benign_false_positive_rate"])]
          .round(4).to_string(), flush=True)
    RESULTS["paired_differences"] = diff.round(4).to_dict(orient="records")
    RESULTS["evaluated_rows"] = int(len(yt)); RESULTS["evaluated_groups"] = int(pd.Series(groups).nunique())
    RESULTS["elapsed_minutes"] = round((time.perf_counter() - t0) / 60, 1)


try:
    run()
    STATUS["run"] = "ok"
except Exception:
    STATUS["run"] = "FAILED"
    (OUT / "errors.txt").write_text(traceback.format_exc(), encoding="utf-8")
    traceback.print_exc()
with open(OUT / "cd_results_summary.json", "w", encoding="utf-8") as fh:
    _json.dump({"status": STATUS, "results": RESULTS}, fh, indent=2, default=float)
print("\nSTATUS:", STATUS)
zip_path = _Path(ARTIFACT_DIR) / "cross_dataset.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob("*"):
        if f.is_file():
            z.write(f, f.relative_to(OUT.parent))
print(f"Saved {zip_path} — send this file back.")
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    pass
