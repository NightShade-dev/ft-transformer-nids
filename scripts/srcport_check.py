# =====================================================================================
# srcport_check.py — Discover Computing revision (fd52bebb): Src Port provenance check
#
# Why: in CSE-CIC-IDS2018 only the Tuesday 20-02-2018 file has a Src Port column; in the other nine
# files the value is missing and the model sees the training median. Src Port can therefore act as a
# file indicator. This script measures that and repeats the main comparison without Src Port.
#
#   A. Src Port availability by source file and by class (training reservoir, validation, test sample)
#   B. Benign -> Infiltration false positives of the paper model, by source file and Src Port availability
#   C. FT-Transformer, Random Forest and XGBoost retrained WITHOUT Src Port (seeds 42, 43, 44),
#      evaluated on the same 300,000-flow holdout with the paired group bootstrap
#   D. Checkpoint selection by prevalence-adjusted validation Macro-F1 versus the standard criterion
#      (one FT-Transformer run, both criteria tracked in the same run), with and without Src Port
#   E. (optional) cross-dataset test of the no-Src-Port models on CIC-IDS2017
#
# HOW TO RUN (Google Colab, T4 GPU) — same as seed_repeats.py:
#   1. Open the ORIGINAL notebook CICIDS2018_FTTransformer.ipynb; set RUN_VALIDATION_ABLATION = False.
#   2. Upload this file to /content/srcport_check.py.
#      Optional for part E: also upload cross_dataset.py and GeneratedLabelledFlows.zip to /content/.
#   3. Runtime -> Run all. When the notebook has finished, add ONE cell at the end:
#          %run -i /content/srcport_check.py
#   4. Download artifacts/srcport_check.zip (offered automatically) and send it back.
# Extra runtime after the notebook: about 35-45 minutes on a T4 (about 25 without part E and extra seeds).
# =====================================================================================
SEEDS = [42, 43, 44]           # part C; use [42] to save about 15 minutes
RUN_CHECKPOINT_TEST = True     # part D
RUN_CROSS_DATASET = True       # part E, only if /content/cross_dataset.py and the 2017 zip exist
CROSS_DATASET_SCRIPT = "/content/cross_dataset.py"

import time, json as _json, zipfile, traceback, subprocess as _sp, sys as _sys
from pathlib import Path as _Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

if globals().get("prepared_final") is None or globals().get("final_model") is None:
    raise RuntimeError("Run the ORIGINAL notebook to the end in THIS runtime first, then run this script in a new cell.")

OUT = _Path(ARTIFACT_DIR) / "srcport_check"
OUT.mkdir(parents=True, exist_ok=True)
STATUS, RESULTS = {}, {}
LE = prepared_final["label_encoder"]; NAMES = list(LE.classes_); K = len(NAMES)
FC = list(prepared_final["feature_columns"])
BEN, INF = NAMES.index("Benign"), NAMES.index("Infiltration")
SRC = next((c for c in FC if c.strip().lower() == "src port"), None)
X_TR, Y_TR = prepared_final["X_train"], np.asarray(prepared_final["y_train"])
X_VAL, Y_VAL = prepared_final["X_validation"], np.asarray(prepared_final["y_validation"])
X_TEST, Y_TEST = prepared_final["X_test"], np.asarray(prepared_final["y_test"])
TEST_GROUPS = prepared_final["test_frame"]["__group_id"].astype(str).to_numpy()
BASE_SEED = RANDOM_SEED


def _section(name, fn):
    t0 = time.perf_counter()
    print(f"\n===== {name} =====", flush=True)
    try:
        fn(); STATUS[name] = f"ok ({(time.perf_counter() - t0) / 60:.1f} min)"
    except Exception:
        STATUS[name] = "FAILED"
        with open(OUT / "errors.txt", "a", encoding="utf-8") as fh:
            fh.write(f"\n--- {name} ---\n{traceback.format_exc()}")
        traceback.print_exc()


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
    return {"accuracy": tp.sum() / total if total else np.nan, "macro_f1": f1.mean(),
            "macro_f1_observed": f1[observed].mean() if observed.any() else np.nan,
            "weighted_f1": (f1 * support).sum() / support.sum() if support.sum() else np.nan}, precision, recall, f1


def metrics_row(name, pred, extra=None):
    cm = confusion(Y_TEST, pred, K)
    s, p, r, f = scores_from_cm(cm)
    rare = [NAMES.index(c) for c in ["SQL Injection", "Brute Force-XSS", "Brute Force-Web", "Infiltration"] if c in NAMES]
    row = {"model": name, **s, "rare_class_mean_f1": float(np.mean(f[rare])), "infiltration_precision": p[INF],
           "infiltration_recall": r[INF], "benign_to_infiltration": int(cm[BEN, INF])}
    row.update(extra or {})
    return row


def paired_bootstrap(predictions, reference, repeats=500, seed=943):
    groups = TEST_GROUPS; ug = np.asarray(pd.unique(groups))
    gi = pd.Series(np.arange(len(ug)), index=ug).loc[groups].to_numpy()
    gcm = {m: np.bincount((gi * K + Y_TEST) * K + p, minlength=len(ug) * K * K).reshape(len(ug), K, K).astype(np.float64)
           for m, p in predictions.items()}
    rng = np.random.default_rng(seed); rows = []
    for r in range(repeats):
        sampled = rng.choice(ug, size=len(ug), replace=True)
        counts = np.bincount(pd.Series(np.arange(len(ug)), index=ug).loc[sampled].to_numpy(), minlength=len(ug)).astype(np.float64)
        for m, cms in gcm.items():
            rows.append({"repeat": r, "model": m, **scores_from_cm(np.tensordot(counts, cms, axes=1))[0]})
    runs = pd.DataFrame(rows); mets = ["accuracy", "macro_f1", "macro_f1_observed", "weighted_f1"]
    point = {m: scores_from_cm(confusion(Y_TEST, p, K))[0] for m, p in predictions.items()}
    ci = [{"model": m, "metric": x, "point_estimate": point[m][x], "ci_2.5": runs.loc[runs.model == m, x].quantile(.025),
           "ci_97.5": runs.loc[runs.model == m, x].quantile(.975)} for m in predictions for x in mets]
    ref = runs[runs.model == reference].set_index("repeat"); diffs = []
    for m in predictions:
        if m == reference:
            continue
        o = runs[runs.model == m].set_index("repeat")
        for x in mets:
            d = ref[x] - o[x]
            diffs.append({"comparison": f"{reference} minus {m}", "metric": x, "point_difference": point[reference][x] - point[m][x],
                          "ci_2.5": d.quantile(.025), "ci_97.5": d.quantile(.975), "share_resamples_difference_le_0": float((d <= 0).mean())})
    return pd.DataFrame(ci), pd.DataFrame(diffs)


def source_file(frame):
    if "__source_file" in frame.columns:
        return frame["__source_file"].astype(str).map(lambda s: _Path(s).name)
    return frame["__group_id"].astype(str).str.split("|").str[0].map(lambda s: _Path(s).name)


def natural_validation_counts():
    raw = experiment_data["raw_count_report"]
    val = raw[raw["partition"].astype(str).str.lower().str.startswith("val")].set_index("label")["raw_count"]
    return np.array([float(val.get(c, 0)) for c in NAMES])


def prevalence_adjusted(y_val, pred_val, natural):
    cm = confusion(y_val, pred_val, K); support = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = np.where(support[:, None] > 0, cm / support[:, None], 0.0)
    return scores_from_cm(rates * natural[:, None])[0]


def _xgb():
    try:
        from xgboost import XGBClassifier
    except ImportError:
        _sp.run([_sys.executable, "-m", "pip", "install", "-q", "xgboost"], check=True)
        from xgboost import XGBClassifier
    return XGBClassifier


# ---------------- A. availability ----------------
def part_a():
    if SRC is None:
        raise RuntimeError("Src Port is not among the model features; nothing to check.")
    rows, cls_rows = [], []
    for part, key in (("training reservoir", "train_frame"), ("validation reservoir", "validation_frame"), ("test sample", "test_frame")):
        fr = prepared_final[key]
        f = source_file(fr); present = fr[SRC].notna()
        t = pd.DataFrame({"file": f, "present": present, "Label": fr["Label"].astype(str)})
        g = t.groupby("file").agg(rows=("present", "size"), src_port_present=("present", "mean")).reset_index()
        g.insert(0, "partition", part); rows.append(g)
        c = t.groupby("Label").agg(rows=("present", "size"), src_port_present=("present", "mean")).reset_index()
        c.insert(0, "partition", part); cls_rows.append(c)
    by_file = pd.concat(rows, ignore_index=True); by_class = pd.concat(cls_rows, ignore_index=True)
    by_file.to_csv(OUT / "a_srcport_by_file.csv", index=False); by_class.to_csv(OUT / "a_srcport_by_class.csv", index=False)
    print(by_file.round(4).to_string()); print(by_class.round(4).to_string())
    # how informative is availability alone? (training reservoir)
    tr = prepared_final["train_frame"]
    tab = pd.crosstab(tr["Label"].astype(str), tr[SRC].notna(), normalize="index")
    tab.to_csv(OUT / "a_label_by_availability_train.csv")
    RESULTS["share_src_port_present"] = {p: float(by_file[by_file.partition == p].eval("rows*src_port_present").sum()
                                              / by_file[by_file.partition == p]["rows"].sum()) for p in by_file.partition.unique()}


# ---------------- B. Infiltration false positives by file ----------------
def part_b():
    pred = torch_probabilities(final_model, X_TEST).argmax(axis=1)
    fr = prepared_final["test_frame"]
    t = pd.DataFrame({"file": source_file(fr).to_numpy(), "src_port_present": fr[SRC].notna().to_numpy(),
                      "true": Y_TEST, "pred": pred})
    ben = t[t.true == BEN]
    g = ben.groupby("file").agg(benign=("pred", "size"), benign_to_infiltration=("pred", lambda s: int((s == INF).sum())),
                                src_port_present=("src_port_present", "mean")).reset_index()
    g["fp_rate"] = g.benign_to_infiltration / g.benign
    g["share_of_all_fp"] = g.benign_to_infiltration / max(1, g.benign_to_infiltration.sum())
    g.sort_values("benign_to_infiltration", ascending=False).to_csv(OUT / "b_infiltration_fp_by_file.csv", index=False)
    by_av = ben.groupby("src_port_present").agg(benign=("pred", "size"), fp=("pred", lambda s: int((s == INF).sum()))).reset_index()
    by_av["fp_rate"] = by_av.fp / by_av.benign
    by_av.to_csv(OUT / "b_infiltration_fp_by_availability.csv", index=False)
    inf = t[t.true == INF]
    RESULTS["infiltration_test_src_port_present_share"] = float(inf.src_port_present.mean()) if len(inf) else None
    RESULTS["fp_by_availability"] = by_av.to_dict(orient="records")
    print(g.sort_values("benign_to_infiltration", ascending=False).round(4).to_string()); print(by_av.round(4).to_string())


# ---------------- C. main comparison without Src Port ----------------
KEEP = None


def _balanced(keep, seed):
    globals()["RANDOM_SEED"] = seed
    try:
        reset_random_seed(seed)
        Xb, yb, _ = balance_training_vectors(X_TR[:, keep], Y_TR, FINAL_BALANCING, LE)
    finally:
        globals()["RANDOM_SEED"] = BASE_SEED
    return Xb, yb


def _train_ft(Xb, yb, keep, seed):
    reset_random_seed(seed)
    model, _, audit = train_torch_classifier(FTTransformerClassifier(n_features=len(keep), n_classes=K), Xb, yb,
                                             X_VAL[:, keep], Y_VAL, loss_mode=loss_mode_for_strategy(FINAL_BALANCING))
    return model, audit


def part_c():
    global KEEP
    KEEP = [i for i, c in enumerate(FC) if c != SRC]
    XGB = _xgb(); rows, all_ci, all_diff = [], [], []
    for seed in SEEDS:
        Xb, yb = _balanced(KEEP, seed)
        preds = {}
        model, audit = _train_ft(Xb, yb, KEEP, seed)
        preds["FT-Transformer"] = torch_probabilities(model, X_TEST[:, KEEP]).argmax(1)
        if seed == SEEDS[0]:
            globals()["_FT_NOSRC"] = model
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(Xb, yb)
        preds["Random Forest"] = rf.predict_proba(X_TEST[:, KEEP]).argmax(1)
        if seed == SEEDS[0]:
            globals()["_RF_NOSRC"] = rf
        else:
            del rf
        params = dict(objective="multi:softprob", num_class=K, n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8,
                      colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss", early_stopping_rounds=50, random_state=seed)
        try:
            xgb = XGB(device="cuda", **params).fit(Xb, yb, eval_set=[(X_VAL[:, KEEP], Y_VAL)], verbose=False)
        except Exception:
            xgb = XGB(n_jobs=-1, **params).fit(Xb, yb, eval_set=[(X_VAL[:, KEEP], Y_VAL)], verbose=False)
        preds["XGBoost"] = xgb.predict_proba(X_TEST[:, KEEP]).argmax(1)
        if seed == SEEDS[0]:
            globals()["_XGB_NOSRC"] = xgb
        for m, p in preds.items():
            rows.append(metrics_row(m, p, {"seed": seed, "features": len(KEEP)}))
        ci, diff = paired_bootstrap(preds, "FT-Transformer")
        ci.insert(0, "seed", seed); diff.insert(0, "seed", seed); all_ci.append(ci); all_diff.append(diff)
        pd.DataFrame(rows).to_csv(OUT / "c_nosrc_metrics.csv", index=False)
        print(pd.DataFrame(rows).round(4).to_string(), flush=True)
    pd.concat(all_ci).to_csv(OUT / "c_nosrc_bootstrap_ci.csv", index=False)
    d = pd.concat(all_diff); d.to_csv(OUT / "c_nosrc_paired_differences.csv", index=False)
    print(d[d.metric.isin(["macro_f1", "accuracy"])].round(4).to_string())
    RESULTS["nosrc_metrics"] = pd.DataFrame(rows).round(4).to_dict(orient="records")
    RESULTS["nosrc_paired"] = d.round(4).to_dict(orient="records")


# ---------------- D. checkpoint criterion ----------------
def _train_track_both(keep, natural, label, max_epochs=MAX_EPOCHS, patience=EARLY_STOPPING_PATIENCE):
    Xb, yb = _balanced(keep, BASE_SEED)
    reset_random_seed(BASE_SEED)
    model = FTTransformerClassifier(n_features=len(keep), n_classes=K).to(DEVICE)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xb), torch.from_numpy(yb)), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=FT_HPARAMS.learning_rate, weight_decay=FT_HPARAMS.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    best = {"standard": (-1, None, 0), "prevalence_adjusted": (-1, None, 0)}; stale = {k: 0 for k in best}; hist = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb_ in loader:
            xb, yb_ = xb.to(DEVICE, non_blocking=True), yb_.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = crit(model(xb), yb_)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        pv = torch_probabilities(model, X_VAL[:, keep]).argmax(1)
        std = scores_from_cm(confusion(Y_VAL, pv, K))[0]["macro_f1_observed"]
        adj = prevalence_adjusted(Y_VAL, pv, natural)["macro_f1"]
        hist.append({"epoch": epoch, "validation_macro_f1_observed": std, "prevalence_adjusted_macro_f1": adj})
        for crit_name, val in (("standard", std), ("prevalence_adjusted", adj)):
            if val > best[crit_name][0]:
                best[crit_name] = (val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch); stale[crit_name] = 0
            else:
                stale[crit_name] += 1
        print(f"[{label}] epoch {epoch}: val Macro-F1 {std:.4f} | prevalence-adjusted {adj:.4f}", flush=True)
        if min(stale.values()) >= patience:
            break
    rows = []
    for crit_name, (val, state, ep) in best.items():
        model.load_state_dict(state)
        pred = torch_probabilities(model, X_TEST[:, keep]).argmax(1)
        rows.append(metrics_row(f"FT-Transformer ({label}), selected by {crit_name}", pred,
                                {"selected_epoch": ep, "selection_value": val}))
    pd.DataFrame(hist).to_csv(OUT / f"d_history_{label.replace(' ', '_')}.csv", index=False)
    return rows


def part_d():
    natural = natural_validation_counts()
    rows = _train_track_both(list(range(len(FC))), natural, "all features")
    rows += _train_track_both([i for i, c in enumerate(FC) if c != SRC], natural, "without Src Port")
    t = pd.DataFrame(rows); t.to_csv(OUT / "d_checkpoint_criterion.csv", index=False)
    print(t.round(4).to_string()); RESULTS["checkpoint_criterion"] = t.round(4).to_dict(orient="records")


# ---------------- E. cross-dataset without Src Port ----------------
def part_e():
    src = _Path(CROSS_DATASET_SCRIPT)
    if not src.exists():
        STATUS["E skipped"] = "cross_dataset.py not found"; return
    code = src.read_text(encoding="utf-8").split("\ntry:\n    run()")[0]
    ns = dict(globals()); exec(code, ns)
    feats_all = FC; feats = [c for c in FC if c != SRC]
    data, _, fmap, unmatched = ns["read_2017"](feats_all)
    if len(data) > ns["EVAL_MAX_ROWS"]:
        data = data.sample(n=ns["EVAL_MAX_ROWS"], random_state=ns["SAMPLE_SEED"]).reset_index(drop=True)
    yt = LE.transform(data["Label"]); groups = data["__group_id"].astype(str).to_numpy()
    Xt_all = prepared_final["preprocessor"].transform(data[feats_all]).astype(np.float32)
    keep = [i for i, c in enumerate(FC) if c != SRC]; Xt = Xt_all[:, keep]
    preds = {"FT-Transformer": torch_probabilities(globals()["_FT_NOSRC"], Xt).argmax(1),
             "Random Forest": globals()["_RF_NOSRC"].predict_proba(Xt).argmax(1),
             "XGBoost": globals()["_XGB_NOSRC"].predict_proba(Xt).argmax(1)}
    rows = []
    for m, p in preds.items():
        cm = confusion(yt, p, K)
        rows.append({"model": m, **scores_from_cm(cm)[0], **ns["binary_scores"](cm, BEN)})
    t = pd.DataFrame(rows); t.to_csv(OUT / "e_cross_dataset_nosrc_metrics.csv", index=False)
    ci, diff = ns["group_bootstrap"](yt, preds, groups, K, BEN, repeats=500, seed=943)
    ci.to_csv(OUT / "e_cross_dataset_nosrc_ci.csv", index=False); diff.to_csv(OUT / "e_cross_dataset_nosrc_paired.csv", index=False)
    print(t.round(4).to_string()); RESULTS["cross_dataset_nosrc"] = t.round(4).to_dict(orient="records")


_section("A Src Port availability", part_a)
_section("B Infiltration false positives by file", part_b)
_section("C main comparison without Src Port", part_c)
if RUN_CHECKPOINT_TEST:
    _section("D checkpoint criterion", part_d)
if RUN_CROSS_DATASET and STATUS.get("C main comparison without Src Port", "").startswith("ok"):
    _section("E cross-dataset without Src Port", part_e)

with open(OUT / "results_summary.json", "w", encoding="utf-8") as fh:
    _json.dump({"status": STATUS, "results": RESULTS}, fh, indent=2, default=float)
print("\nSTATUS:", STATUS)
zip_path = _Path(ARTIFACT_DIR) / "srcport_check.zip"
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
