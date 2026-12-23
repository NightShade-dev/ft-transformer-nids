# =====================================================================================
# revision_analyses.py  —  Discover Computing revision (fd52bebb): E1, E2, E3, E4, E6, E9
# (+ optional E5 port ablation, E8 balancing sensitivity) and the test-group size summary.
#
# HOW TO RUN (Google Colab, T4 GPU):
#   1. Open your ORIGINAL notebook CICIDS2018_FTTransformer.ipynb.
#   2. In the flags cell set:  RUN_VALIDATION_ABLATION = False   (saves ~2 hours; not needed here)
#      Keep EXECUTION_PROFILE = "paper_q1" and every other flag unchanged.
#   3. Upload the PAPER checkpoint (models/fttransformer_checkpoint.pt from your artifact zip) to
#      /content/paper_checkpoint/fttransformer_checkpoint.pt
#      (NOT into artifacts/models — the rerun overwrites that file.)
#   4. Upload this file to /content/revision_analyses.py
#   5. Runtime -> Run all.  When the original notebook has finished, add ONE new cell at the end:
#          %run -i /content/revision_analyses.py
#   6. Download artifacts/revision.zip (it is offered automatically) and send it back.
#
# Every section is isolated: if one fails, the error is written to revision/errors.txt and the
# rest still run.  Nothing here touches the final test set during any selection step:
# thresholds and the sensitivity grid are chosen on validation data only.
# =====================================================================================

# ---------------- configuration ----------------
PAPER_CHECKPOINT = "/content/paper_checkpoint/fttransformer_checkpoint.pt"
FLOWS_PER_DAY = 10_000_000          # example network volume for the false-alert estimate
RUN_XGBOOST = True                  # E2
RUN_LGBM_BAGGING_FIX = True         # E2: LightGBM with subsample_freq=1 so subsample=0.8 takes effect
RUN_INFILTRATION_ANALYSIS = True    # E3
RUN_EXTRA_SHAP = True               # E4
RUN_TIMING = True                   # E9
RUN_PORT_ABLATION = False           # E5  (~10 min) — set True if you have time
RUN_BALANCING_SENSITIVITY = False   # E8  (~45-60 min) — set True if you have time
PAPER_REFERENCE = {                 # values in the submitted paper, used to check reproduction
    "FT-Transformer": (0.761667, 0.692164), "MLP": (0.783513, 0.633393),
    "Random Forest": (0.874943, 0.688534), "LightGBM": (0.834697, 0.628674),
}

import traceback, zipfile, json as _json
from pathlib import Path as _Path
OUT = _Path(ARTIFACT_DIR) / "revision"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
STATUS = {}
RESULTS = {}

def _section(name, fn):
    print(f"\n========== {name} ==========", flush=True)
    t0 = time.perf_counter()
    try:
        fn()
        STATUS[name] = f"ok ({time.perf_counter() - t0:.0f} s)"
    except Exception:
        STATUS[name] = "FAILED — see errors.txt"
        with open(OUT / "errors.txt", "a", encoding="utf-8") as fh:
            fh.write(f"\n===== {name} =====\n{traceback.format_exc()}\n")
        traceback.print_exc()
    print(f"[{name}] {STATUS[name]}", flush=True)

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
        base_recall = ((pred_val == class_index) & is_c).sum() / max(is_c.sum(), 1)
        reachable = target is None or base_recall >= target
        if target is None or not reachable:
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
            "tau": tau, "target_reachable_on_validation": bool(reachable),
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


# ---------------- shared state ----------------
LE = prepared_final["label_encoder"]
CLASS_NAMES = list(LE.classes_)
K = len(CLASS_NAMES)
FC = list(prepared_final["feature_columns"])
X_TEST, Y_TEST = prepared_final["X_test"], np.asarray(prepared_final["y_test"])
X_VAL, Y_VAL = prepared_final["X_validation"], np.asarray(prepared_final["y_validation"])
GROUPS = prepared_final["test_frame"]["__group_id"].astype(str).to_numpy()
IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
RARE_IDX = [IDX[c] for c in RARE_CLASS_NAMES if c in IDX]
TEST_PROBS = {}     # model -> holdout probabilities
VAL_PROBS = {}      # model -> validation probabilities (where available)
paper_model = None


def _metrics_row(name, probs, extra=None):
    pred = probs.argmax(axis=1)
    s, p, r, f = scores_from_cm(confusion(Y_TEST, pred, K))
    row = {"model": name, **s, "rare_class_mean_f1": float(np.mean(f[RARE_IDX])),
           "infiltration_precision": p[IDX["Infiltration"]], "infiltration_recall": r[IDX["Infiltration"]]}
    row.update(extra or {})
    return row


def s0_load_and_check():
    global paper_model
    # (a) the FT-Transformer that the original notebook just retrained = an independent second run
    TEST_PROBS["FT-Transformer (rerun)"] = torch_probabilities(final_model, X_TEST)
    VAL_PROBS["FT-Transformer (rerun)"] = torch_probabilities(final_model, X_VAL)
    # (b) the exact model reported in the paper
    ckpt = torch.load(PAPER_CHECKPOINT, map_location="cpu", weights_only=False)
    assert list(ckpt["feature_columns"]) == FC, "Feature columns differ from the paper checkpoint."
    assert list(ckpt["class_names"]) == CLASS_NAMES, "Class order differs from the paper checkpoint."
    paper_model = FTTransformerClassifier(n_features=len(FC), n_classes=K)
    paper_model.load_state_dict(ckpt["state_dict"])
    paper_model = paper_model.to(DEVICE).eval()
    TEST_PROBS["FT-Transformer"] = torch_probabilities(paper_model, X_TEST)
    VAL_PROBS["FT-Transformer"] = torch_probabilities(paper_model, X_VAL)
    for name, probs in controlled_baseline_probabilities.items():
        TEST_PROBS[name] = np.asarray(probs)
    rows = []
    for name, probs in TEST_PROBS.items():
        row = _metrics_row(name, probs)
        ref = PAPER_REFERENCE.get(name)
        if ref:
            row["paper_accuracy"], row["paper_macro_f1"] = ref
            row["reproduced_exactly"] = bool(abs(row["accuracy"] - ref[0]) < 5e-6 and abs(row["macro_f1"] - ref[1]) < 5e-6)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "s0_reproduction_check.csv", index=False)
    display(table)
    RESULTS["reproduction"] = table.to_dict(orient="records")


def s1_group_sizes():
    sizes = pd.Series(GROUPS).value_counts()
    summary = sizes.describe(percentiles=[0.25, 0.5, 0.75]).to_frame("flows_per_test_group_in_300k_sample").T
    summary.to_csv(OUT / "s1_test_group_size_summary.csv")
    per_class = (pd.DataFrame({"label": LE.inverse_transform(Y_TEST), "group": GROUPS})
                 .groupby("label")["group"].nunique().rename("test_groups_in_300k_sample"))
    per_class.to_csv(OUT / "s1_test_groups_per_class.csv")
    display(summary); display(per_class)
    RESULTS["group_sizes"] = summary.round(1).to_dict(orient="records")[0] | {"n_groups": int(len(sizes))}


def s2_extra_baselines():
    rows = []
    if RUN_XGBOOST:
        try:
            import xgboost
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xgboost"], check=True)
            import xgboost
        from xgboost import XGBClassifier
        params = dict(objective="multi:softprob", num_class=K, n_estimators=800, learning_rate=0.05, max_depth=8,
                      subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                      early_stopping_rounds=50, random_state=RANDOM_SEED)
        start = time.perf_counter()
        try:
            xgb = XGBClassifier(device="cuda", **params)
            xgb.fit(X_train_final, y_train_final, eval_set=[(X_VAL, Y_VAL)], verbose=False)
        except Exception:
            xgb = XGBClassifier(n_jobs=-1, **params)
            xgb.fit(X_train_final, y_train_final, eval_set=[(X_VAL, Y_VAL)], verbose=False)
        seconds = time.perf_counter() - start
        TEST_PROBS["XGBoost"] = xgb.predict_proba(X_TEST)
        VAL_PROBS["XGBoost"] = xgb.predict_proba(X_VAL)
        rows.append(_metrics_row("XGBoost", TEST_PROBS["XGBoost"],
                                 {"training_seconds": seconds, "best_iteration": int(getattr(xgb, "best_iteration", -1)),
                                  "xgboost_version": xgboost.__version__}))
    if RUN_LGBM_BAGGING_FIX:
        from lightgbm import LGBMClassifier, early_stopping
        start = time.perf_counter()
        lgbm = LGBMClassifier(objective="multiclass", num_class=K, n_estimators=800, learning_rate=0.05, num_leaves=63,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_SEED,
                              n_jobs=-1, verbosity=-1)
        lgbm.fit(X_train_final, y_train_final, eval_set=[(X_VAL, Y_VAL)],
                 callbacks=[early_stopping(stopping_rounds=50, verbose=False)])
        TEST_PROBS["LightGBM (bagging active)"] = lgbm.predict_proba(X_TEST)
        rows.append(_metrics_row("LightGBM (bagging active)", TEST_PROBS["LightGBM (bagging active)"],
                                 {"training_seconds": time.perf_counter() - start}))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "s2_extra_baselines.csv", index=False)
    display(table)
    RESULTS["extra_baselines"] = table.to_dict(orient="records")


def s3_bootstrap_all_models():
    preds = {m: p.argmax(axis=1) for m, p in TEST_PROBS.items()}
    preds = {"FT-Transformer": preds.pop("FT-Transformer"), **preds}
    runs, ci, diff = paired_group_bootstrap(Y_TEST, preds, GROUPS, K, repeats=Q1_BOOTSTRAP_REPEATS,
                                            seed=RANDOM_SEED + 901, reference="FT-Transformer")
    runs.to_csv(OUT / "s3_bootstrap_runs_all_models.csv", index=False)
    ci.to_csv(OUT / "s3_bootstrap_95ci_all_models.csv", index=False)
    diff.to_csv(OUT / "s3_paired_differences_vs_ft.csv", index=False)
    display(ci.pivot(index="model", columns="metric", values=["point_estimate", "ci_2.5", "ci_97.5"]).round(4))
    display(diff.round(4))
    RESULTS["bootstrap_ci"] = ci.round(4).to_dict(orient="records")
    RESULTS["paired_differences"] = diff.round(4).to_dict(orient="records")


def s4_prevalence_adjusted_validation():
    raw = experiment_data["raw_count_report"]
    val = raw[raw["partition"].astype(str).str.lower().str.startswith("val")].set_index("label")["raw_count"]
    natural = np.array([float(val.get(c, 0)) for c in CLASS_NAMES])
    rows, per_class_all = [], []
    for model, probs in VAL_PROBS.items():
        summary, per_class = prevalence_adjusted_scores(Y_VAL, probs.argmax(axis=1), K, natural)
        summary.insert(0, "model", model)
        rows.append(summary)
        per_class.insert(0, "label", CLASS_NAMES); per_class.insert(0, "model", model)
        test_f1 = scores_from_cm(confusion(Y_TEST, TEST_PROBS[model].argmax(axis=1), K))[3]
        per_class["f1_final_holdout"] = test_f1
        per_class_all.append(per_class)
    table = pd.concat(rows, ignore_index=True)
    per_class_table = pd.concat(per_class_all, ignore_index=True)
    table.to_csv(OUT / "s4_prevalence_adjusted_validation.csv", index=False)
    per_class_table.to_csv(OUT / "s4_per_class_validation_vs_holdout.csv", index=False)
    display(table.round(4)); display(per_class_table[per_class_table.model == "FT-Transformer"].round(4))
    RESULTS["prevalence_adjusted_validation"] = table.round(4).to_dict(orient="records")


def _shap_values_for(model, explain_rows, class_index):
    background_idx = np.random.default_rng(RANDOM_SEED).choice(len(prepared_final["X_train"]),
                                                                size=SHAP_BACKGROUND_SIZE, replace=False)
    background = torch.from_numpy(prepared_final["X_train"][background_idx]).to(DEVICE)
    explainer = shap.GradientExplainer(model, background)
    raw = explainer.shap_values(torch.from_numpy(explain_rows).to(DEVICE))
    values = select_class_shap_values(raw, class_index, len(explain_rows), len(FC), K)
    with torch.no_grad():
        base = float(model(background).float().mean(dim=0)[class_index].cpu())
    return values, base


def _summary_plot(values, rows, title, path):
    plt.figure(figsize=(9, 6.5))
    shap.summary_plot(values, rows, feature_names=FC, show=False, max_display=15)
    plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=300, bbox_inches="tight"); plt.close("all")


def s5_infiltration():
    inf, benign = IDX["Infiltration"], IDX["Benign"]
    p_val, p_test = VAL_PROBS["FT-Transformer"], TEST_PROBS["FT-Transformer"]
    # (c) operating points chosen on validation recall only
    table = threshold_table(p_val, Y_VAL, p_test, Y_TEST, inf, benign, K, flows_per_day=FLOWS_PER_DAY)
    table.to_csv(OUT / "s5c_infiltration_operating_points.csv", index=False)
    display(table.round(4))
    RESULTS["infiltration_operating_points"] = table.round(5).to_dict(orient="records")
    from sklearn.metrics import precision_recall_curve, average_precision_score
    precision, recall, _ = precision_recall_curve(Y_TEST == inf, p_test[:, inf])
    plt.figure(figsize=(6, 4.5))
    plt.plot(recall, precision, lw=1.5, label=f"FT-Transformer (AP = {average_precision_score(Y_TEST == inf, p_test[:, inf]):.4f})")
    for _, r in table.iterrows():
        plt.scatter(r["holdout_recall"], r["holdout_precision"], s=30)
        plt.annotate(r["operating_point"], (r["holdout_recall"], r["holdout_precision"]), fontsize=7)
    plt.xlabel("Recall (Infiltration)"); plt.ylabel("Precision (Infiltration)")
    plt.title("Infiltration precision-recall on the 300,000-flow holdout"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "s5c_infiltration_pr_operating_points.png", dpi=300); plt.close("all")

    # (a) SHAP for the Infiltration logit on three groups of real holdout flows
    pred = p_test.argmax(axis=1)
    rng = np.random.default_rng(RANDOM_SEED + 50)
    groups = {
        "true_infiltration": np.flatnonzero((Y_TEST == inf) & (pred == inf)),
        "benign_predicted_infiltration": np.flatnonzero((Y_TEST == benign) & (pred == inf)),
        "benign_correct": np.flatnonzero((Y_TEST == benign) & (pred == benign)),
    }
    chosen = {g: rng.choice(ix, size=min(100, len(ix)), replace=False) for g, ix in groups.items()}
    all_idx = np.concatenate(list(chosen.values()))
    values, base = _shap_values_for(paper_model, X_TEST[all_idx], inf)
    labels = np.concatenate([[g] * len(ix) for g, ix in chosen.items()])
    imp = pd.DataFrame({"feature": FC})
    for g in chosen:
        imp[f"mean_abs_shap_{g}"] = np.abs(values[labels == g]).mean(axis=0)
        imp[f"mean_shap_{g}"] = values[labels == g].mean(axis=0)
    imp["mean_abs_shap_all"] = np.abs(values).mean(axis=0)
    imp = imp.sort_values("mean_abs_shap_all", ascending=False)
    imp.to_csv(OUT / "s5a_infiltration_shap_importance.csv", index=False)
    display(imp.head(15).round(4))
    _summary_plot(values, X_TEST[all_idx], "SHAP values for the Infiltration logit (300 holdout flows)",
                  OUT / "figures" / "s5a_infiltration_shap_summary.png")
    fp_pos = np.flatnonzero(labels == "benign_predicted_infiltration")
    if len(fp_pos):
        i = fp_pos[0]
        explanation = shap.Explanation(values=values[i], base_values=base, data=X_TEST[all_idx][i], feature_names=FC)
        plt.figure(); shap.plots.waterfall(explanation, max_display=12, show=False)
        plt.title("Benign flow misclassified as Infiltration: local SHAP (Infiltration logit)")
        plt.tight_layout(); plt.savefig(OUT / "figures" / "s5a_infiltration_fp_waterfall.png", dpi=300, bbox_inches="tight"); plt.close("all")
    # (b) overlap of the top features between Benign and Infiltration
    top = imp["feature"].head(5).tolist()
    Xtr, ytr = prepared_final["X_train"], np.asarray(prepared_final["y_train"])
    rows = []
    fig, axes = plt.subplots(1, len(top), figsize=(3.2 * len(top), 3.6))
    for ax, feat in zip(np.atleast_1d(axes), top):
        j = FC.index(feat)
        tb, ti = Xtr[ytr == benign, j], Xtr[ytr == inf, j]
        fp_rows, ti_test = X_TEST[groups["benign_predicted_infiltration"], j], X_TEST[Y_TEST == inf, j]
        rows.append({"feature": feat,
                     "ks_train_benign_vs_infiltration": ks_statistic(tb, ti),
                     "ks_test_falsepositives_vs_true_infiltration": ks_statistic(fp_rows, ti_test),
                     "ks_test_falsepositives_vs_correct_benign": ks_statistic(fp_rows, X_TEST[groups["benign_correct"], j])})
        ax.boxplot([tb, ti, fp_rows, ti_test], showfliers=False)
        ax.set_xticks([1, 2, 3, 4], ["Train\nBenign", "Train\nInfilt.", "Test FP\n(Benign)", "Test\nInfilt."], fontsize=7)
        ax.set_title(feat, fontsize=8)
    plt.suptitle("Standardized feature values: Benign vs Infiltration (top-5 SHAP features)", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "s5b_infiltration_feature_overlap.png", dpi=300); plt.close("all")
    overlap = pd.DataFrame(rows)
    overlap.to_csv(OUT / "s5b_infiltration_feature_overlap_ks.csv", index=False)
    display(overlap.round(4))
    RESULTS["infiltration_top_features"] = top
    RESULTS["infiltration_overlap_ks"] = overlap.round(4).to_dict(orient="records")
    RESULTS["infiltration_shap_group_sizes"] = {g: int(len(ix)) for g, ix in chosen.items()}


def s6_extra_shap():
    rng = np.random.default_rng(RANDOM_SEED + 60)
    out = {}
    for cls in ["Bot", "SSH-Bruteforce"]:
        c = IDX[cls]
        own = np.flatnonzero(Y_TEST == c); other = np.flatnonzero(Y_TEST != c)
        idx = np.concatenate([rng.choice(own, size=min(250, len(own)), replace=False),
                              rng.choice(other, size=250, replace=False)])
        values, _ = _shap_values_for(paper_model, X_TEST[idx], c)
        imp = (pd.DataFrame({"feature": FC, "mean_abs_shap": np.abs(values).mean(axis=0),
                             "mean_abs_shap_own_class": np.abs(values[: min(250, len(own))]).mean(axis=0)})
               .sort_values("mean_abs_shap", ascending=False))
        imp.to_csv(OUT / f"s6_shap_importance_{cls}.csv", index=False)
        _summary_plot(values, X_TEST[idx], f"SHAP values for the {cls} logit (500 holdout flows)",
                      OUT / "figures" / f"s6_shap_summary_{cls}.png")
        out[cls] = imp.head(8)["feature"].tolist()
        display(imp.head(10).round(4))
    RESULTS["extra_shap_top_features"] = out


def s7_timing():
    n = min(100_000, len(prepared_final["test_frame"]))
    raw = prepared_final["test_frame"][FC].iloc[:n]
    prepared_final["preprocessor"].transform(raw.iloc[:2000])
    t0 = time.perf_counter(); Xp = prepared_final["preprocessor"].transform(raw).astype(np.float32); pre = time.perf_counter() - t0
    bench = benchmark_model_level_inference(paper_model, X_TEST)
    inf_fps = float(bench["flows_per_second"].iloc[0])
    sample = X_TEST[:100]
    _shap_values_for(paper_model, X_TEST[:5], IDX["Infiltration"])
    t0 = time.perf_counter(); _shap_values_for(paper_model, sample, IDX["Infiltration"]); shap_s = time.perf_counter() - t0
    pre_fps = n / pre
    table = pd.DataFrame([
        {"stage": "preprocessing (imputation + scaling transform, CPU)", "flows": n, "seconds": pre, "flows_per_second": pre_fps},
        {"stage": "model inference (batched, GPU)", "flows": int(bench["rows"].iloc[0]), "seconds": float(bench["elapsed_seconds"].iloc[0]), "flows_per_second": inf_fps},
        {"stage": "preprocessing + inference combined", "flows": n, "seconds": np.nan, "flows_per_second": 1 / (1 / pre_fps + 1 / inf_fps)},
        {"stage": "SHAP GradientExplainer, one class, per explained flow", "flows": len(sample), "seconds": shap_s, "flows_per_second": len(sample) / shap_s},
    ])
    table["not_measured"] = "packet capture, CICFlowMeter feature extraction, queuing, alerting"
    table.to_csv(OUT / "s7_end_to_end_timing.csv", index=False)
    display(table.round(3))
    RESULTS["timing"] = table.round(3).to_dict(orient="records")


def _train_ft(Xtr, ytr, Xval, max_epochs):
    reset_random_seed(RANDOM_SEED)
    model, _, audit = train_torch_classifier(
        FTTransformerClassifier(n_features=Xtr.shape[1], n_classes=K), Xtr, ytr, Xval, Y_VAL,
        loss_mode=loss_mode_for_strategy(FINAL_BALANCING), max_epochs=max_epochs)
    return model, audit


def s8_port_ablation():
    ports = [c for c in FC if c.strip().lower() in {"src port", "dst port"}]
    variants = {"without Src Port and Dst Port": ports, "without Src Port only": [c for c in ports if c.lower().startswith("src")]}
    rows = []
    for label, drop in variants.items():
        if not drop:
            continue
        keep = [i for i, c in enumerate(FC) if c not in drop]
        Xb, yb, _ = balance_training_vectors(prepared_final["X_train"][:, keep], prepared_final["y_train"], FINAL_BALANCING, LE)
        model, audit = _train_ft(Xb, yb, X_VAL[:, keep], MAX_EPOCHS)
        probs = torch_probabilities(model, X_TEST[:, keep])
        TEST_PROBS[f"FT-Transformer {label}"] = probs
        rows.append(_metrics_row(f"FT-Transformer {label}", probs, {"dropped": ", ".join(drop), "training_seconds": audit["training_seconds"]}))
        start = time.perf_counter()
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_SEED).fit(Xb, yb)
        rows.append(_metrics_row(f"Random Forest {label}", rf.predict_proba(X_TEST[:, keep]), {"dropped": ", ".join(drop), "training_seconds": time.perf_counter() - start}))
    rows.append(_metrics_row("FT-Transformer (paper, all features)", TEST_PROBS["FT-Transformer"]))
    rows.append(_metrics_row("FT-Transformer (rerun, all features)", TEST_PROBS["FT-Transformer (rerun)"]))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "s8_port_ablation.csv", index=False)
    display(table.round(4))
    RESULTS["port_ablation"] = table.round(4).to_dict(orient="records")


def s9_balancing_sensitivity():
    global SMOTE_TARGET_PER_CLASS, DEFAULT_MAX_SYNTHETIC_TO_REAL, SQL_INJECTION_MAX_SYNTHETIC_TO_REAL
    saved = (SMOTE_TARGET_PER_CLASS, DEFAULT_MAX_SYNTHETIC_TO_REAL, SQL_INJECTION_MAX_SYNTHETIC_TO_REAL)
    raw = experiment_data["raw_count_report"]
    val = raw[raw["partition"].astype(str).str.lower().str.startswith("val")].set_index("label")["raw_count"]
    natural = np.array([float(val.get(c, 0)) for c in CLASS_NAMES])
    Xr, yr = prepared_final["X_train"], np.asarray(prepared_final["y_train"])
    rows = []
    try:
        for cap in (10_000, 20_000, 30_000):
            rng = np.random.default_rng(RANDOM_SEED)
            keep = np.concatenate([rng.choice(np.flatnonzero(yr == c), size=min(cap, int((yr == c).sum())), replace=False)
                                   for c in np.unique(yr)])
            for ratio in (0, 2, 5, 10):
                SMOTE_TARGET_PER_CLASS = cap
                DEFAULT_MAX_SYNTHETIC_TO_REAL = float(ratio)
                SQL_INJECTION_MAX_SYNTHETIC_TO_REAL = float(min(3, ratio))
                strategy = "reservoir" if ratio == 0 else "hybrid_capped_smote"
                Xb, yb, report = balance_training_vectors(Xr[keep], yr[keep], strategy, LE)
                model, audit = _train_ft(Xb, yb, X_VAL, ABLATION_MAX_EPOCHS)
                pv = torch_probabilities(model, X_VAL)
                summary, _ = prevalence_adjusted_scores(Y_VAL, pv.argmax(axis=1), K, natural)
                f1 = scores_from_cm(confusion(Y_VAL, pv.argmax(axis=1), K))[3]
                rows.append({"reservoir_cap": cap, "max_synthetic_to_real": ratio, "training_rows": len(yb),
                             "synthetic_rows": int(report["synthetic_rows"].sum()),
                             "validation_macro_f1_observed": summary.loc[0, "macro_f1_observed"],
                             "validation_macro_f1_observed_prevalence_adjusted": summary.loc[1, "macro_f1_observed"],
                             "validation_rare_class_mean_f1": float(np.mean(f1[RARE_IDX])),
                             "training_seconds": audit["training_seconds"]})
                print(rows[-1], flush=True)
    finally:
        SMOTE_TARGET_PER_CLASS, DEFAULT_MAX_SYNTHETIC_TO_REAL, SQL_INJECTION_MAX_SYNTHETIC_TO_REAL = saved
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "s9_balancing_sensitivity_validation_only.csv", index=False)
    display(table.round(4))
    RESULTS["balancing_sensitivity"] = table.round(4).to_dict(orient="records")


# ---------------- run ----------------
_section("S0 load paper checkpoint + reproduction check", s0_load_and_check)
if paper_model is not None:
    _section("S1 test-group size summary", s1_group_sizes)
    _section("S2 E2 extra baselines (XGBoost, LightGBM bagging)", s2_extra_baselines)
    _section("S3 E1 paired group bootstrap, all models", s3_bootstrap_all_models)
    _section("S4 E6 prevalence-adjusted validation", s4_prevalence_adjusted_validation)
    if RUN_INFILTRATION_ANALYSIS:
        _section("S5 E3 Infiltration analysis", s5_infiltration)
    if RUN_EXTRA_SHAP:
        _section("S6 E4 SHAP for Bot and SSH-Bruteforce", s6_extra_shap)
    if RUN_TIMING:
        _section("S7 E9 end-to-end timing", s7_timing)
    if RUN_PORT_ABLATION:
        _section("S8 E5 port ablation", s8_port_ablation)
    if RUN_BALANCING_SENSITIVITY:
        _section("S9 E8 balancing sensitivity (validation only)", s9_balancing_sensitivity)

np.savez_compressed(OUT / "predictions_holdout_and_validation.npz", y_test=Y_TEST, groups=GROUPS, y_validation=Y_VAL,
                    class_names=np.array(CLASS_NAMES),
                    **{f"test__{k}": v.astype(np.float32) for k, v in TEST_PROBS.items()},
                    **{f"val__{k}": v.astype(np.float32) for k, v in VAL_PROBS.items()})
with open(OUT / "revision_results_summary.json", "w", encoding="utf-8") as fh:
    _json.dump({"status": STATUS, "results": RESULTS}, fh, indent=2, default=float)
print("\n========== STATUS =========="); [print(f"{k}: {v}") for k, v in STATUS.items()]
zip_path = _Path(ARTIFACT_DIR) / "revision.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob("*"):
        if f.is_file():
            z.write(f, f.relative_to(OUT.parent))
print(f"Saved {zip_path}  — send this file back.")
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    pass
