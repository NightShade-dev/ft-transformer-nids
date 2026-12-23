# =====================================================================================
# seed_repeats.py — Discover Computing revision (fd52bebb), reviewer item R1-2.7
# Repeats the final FT-Transformer, Random Forest and XGBoost with training seeds 42, 43, 44 on
# CSE-CIC-IDS2018. The group split, the 30,000-flow reservoir, validation and test sets are fixed;
# the seed changes model initialisation, mini-batch order, tree bootstraps and the SMOTE draws.
#
# HOW TO RUN (Google Colab, T4 GPU) — same as revision_analyses.py:
#   1. Open the ORIGINAL notebook CICIDS2018_FTTransformer.ipynb.
#   2. In the flags cell set RUN_VALIDATION_ABLATION = False (keep EXECUTION_PROFILE = "paper_q1").
#   3. Upload this file to /content/seed_repeats.py
#   4. Runtime -> Run all. When the notebook has finished, add ONE cell at the end:
#          %run -i /content/seed_repeats.py
#   5. Download artifacts/seed_repeats.zip (offered automatically) and send it back.
# Extra runtime after the notebook: about 15-20 minutes on a T4.
# =====================================================================================
SEEDS = [42, 43, 44]
MODELS = ["FT-Transformer", "Random Forest", "XGBoost"]

import traceback, zipfile, json as _json, subprocess as _sp, sys as _sys
from pathlib import Path as _Path
if globals().get("prepared_final") is None or globals().get("X_train_final") is None:
    _n = len(globals().get("CSV_FILES") or [])
    raise RuntimeError(
        "The notebook's data are not loaded in this session (prepared_final is None; CSV files found: %d). "
        "Run the ORIGINAL notebook to the end in THIS runtime first (Runtime -> Run all), check that it finds the "
        "CICIDS2018 CSV files and finishes training, then run this script in a new cell at the bottom. "
        "If the runtime disconnected or was restarted, the notebook has to be run again." % _n)
OUT = _Path(ARTIFACT_DIR) / "seed_repeats"
OUT.mkdir(parents=True, exist_ok=True)
STATUS = {}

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




LE = prepared_final["label_encoder"]
CLASS_NAMES = list(LE.classes_)
K = len(CLASS_NAMES)
X_TEST, Y_TEST = prepared_final["X_test"], np.asarray(prepared_final["y_test"])
X_VAL, Y_VAL = prepared_final["X_validation"], np.asarray(prepared_final["y_validation"])
GROUPS = prepared_final["test_frame"]["__group_id"].astype(str).to_numpy()
IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
RARE_IDX = [IDX[c] for c in RARE_CLASS_NAMES if c in IDX]
PREDS = {}   # (model, seed) -> holdout class predictions
ROWS = []


def _record(model, seed, probs, seconds):
    pred = np.asarray(probs).argmax(axis=1)
    PREDS[(model, seed)] = pred
    s, p, r, f = scores_from_cm(confusion(Y_TEST, pred, K))
    ROWS.append({"model": model, "seed": seed, **s, "rare_class_mean_f1": float(np.mean(f[RARE_IDX])),
                 "infiltration_precision": p[IDX["Infiltration"]], "training_seconds": seconds})
    print(f"{model:15s} seed {seed}: acc {s['accuracy']:.4f}  macroF1 {s['macro_f1']:.4f}  obs {s['macro_f1_observed']:.4f}", flush=True)


def _xgb_class():
    try:
        from xgboost import XGBClassifier
    except ImportError:
        _sp.run([_sys.executable, "-m", "pip", "install", "-q", "xgboost"], check=True)
        from xgboost import XGBClassifier
    return XGBClassifier


def run_seed(seed):
    global RANDOM_SEED
    saved = RANDOM_SEED
    try:
        RANDOM_SEED = seed                      # SMOTE inside balance_training_vectors reads this global
        reset_random_seed(seed)
        if seed == saved:
            Xb, yb = X_train_final, y_train_final  # exactly the paper's training vectors
        else:
            Xb, yb, _ = balance_training_vectors(prepared_final["X_train"], prepared_final["y_train"], FINAL_BALANCING, LE)
        if "FT-Transformer" in MODELS:
            if seed == saved and final_model is not None:
                _record("FT-Transformer", seed, torch_probabilities(final_model, X_TEST), float("nan"))
            else:
                reset_random_seed(seed)
                model, _, audit = train_torch_classifier(FTTransformerClassifier(n_features=Xb.shape[1], n_classes=K), Xb, yb,
                                                         X_VAL, Y_VAL, loss_mode=loss_mode_for_strategy(FINAL_BALANCING),
                                                         max_epochs=MAX_EPOCHS)
                _record("FT-Transformer", seed, torch_probabilities(model, X_TEST), audit["training_seconds"])
                del model
        if "Random Forest" in MODELS:
            if seed == saved and "Random Forest" in controlled_baseline_probabilities:
                _record("Random Forest", seed, controlled_baseline_probabilities["Random Forest"], float("nan"))
            else:
                start = time.perf_counter()
                rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(Xb, yb)
                _record("Random Forest", seed, rf.predict_proba(X_TEST), time.perf_counter() - start)
                del rf
        if "XGBoost" in MODELS:
            XGB = _xgb_class()
            params = dict(objective="multi:softprob", num_class=K, n_estimators=800, learning_rate=0.05, max_depth=8,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                          early_stopping_rounds=50, random_state=seed)
            start = time.perf_counter()
            try:
                xgb = XGB(device="cuda", **params).fit(Xb, yb, eval_set=[(X_VAL, Y_VAL)], verbose=False)
            except Exception:
                xgb = XGB(n_jobs=-1, **params).fit(Xb, yb, eval_set=[(X_VAL, Y_VAL)], verbose=False)
            _record("XGBoost", seed, xgb.predict_proba(X_TEST), time.perf_counter() - start)
            del xgb
    finally:
        RANDOM_SEED = saved
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


for _seed in SEEDS:
    print(f"\n========== seed {_seed} ==========", flush=True)
    t0 = time.perf_counter()
    try:
        run_seed(_seed)
        STATUS[f"seed {_seed}"] = f"ok ({time.perf_counter() - t0:.0f} s)"
    except Exception:
        STATUS[f"seed {_seed}"] = "FAILED — see errors.txt"
        with open(OUT / "errors.txt", "a", encoding="utf-8") as fh:
            fh.write(f"\n===== seed {_seed} =====\n{traceback.format_exc()}\n")
        traceback.print_exc()

try:
    runs = pd.DataFrame(ROWS)
    runs.to_csv(OUT / "seed_runs.csv", index=False)
    metrics = ["accuracy", "macro_f1", "macro_f1_observed", "weighted_f1", "rare_class_mean_f1", "infiltration_precision"]
    summary = runs.groupby("model")[metrics].agg(["mean", "std", "min", "max"])
    summary.columns = [f"{m}_{a}" for m, a in summary.columns]
    summary.reset_index().to_csv(OUT / "seed_summary.csv", index=False)
    print(summary.round(4).T.to_string(), flush=True)
    # paired group bootstrap per seed: FT-Transformer(seed s) minus each tree model(seed s)
    diffs = []
    for seed in SEEDS:
        preds = {m: PREDS[(m, seed)] for m in MODELS if (m, seed) in PREDS}
        if "FT-Transformer" not in preds or len(preds) < 2:
            continue
        preds = {"FT-Transformer": preds.pop("FT-Transformer"), **preds}
        _, _, d = paired_group_bootstrap(Y_TEST, preds, GROUPS, K, repeats=Q1_BOOTSTRAP_REPEATS, seed=943)
        d.insert(0, "seed", seed)
        diffs.append(d)
    if diffs:
        diffs = pd.concat(diffs, ignore_index=True)
        diffs.to_csv(OUT / "seed_paired_differences.csv", index=False)
        print(diffs[diffs.metric.isin(["accuracy", "macro_f1"])].round(4).to_string(), flush=True)
    STATUS["summary"] = "ok"
except Exception:
    STATUS["summary"] = "FAILED — see errors.txt"
    with open(OUT / "errors.txt", "a", encoding="utf-8") as fh:
        fh.write(f"\n===== summary =====\n{traceback.format_exc()}\n")
    traceback.print_exc()

np.savez_compressed(OUT / "seed_predictions.npz", y_test=Y_TEST, groups=GROUPS,
                    **{f"{m}__{s}": p.astype(np.int16) for (m, s), p in PREDS.items()})
with open(OUT / "status.json", "w", encoding="utf-8") as fh:
    _json.dump(STATUS, fh, indent=2)
print("\nSTATUS:", STATUS)
zip_path = _Path(ARTIFACT_DIR) / "seed_repeats.zip"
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
