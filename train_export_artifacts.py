"""Reproducible training and artifact export for the Section 4.5 prototype.

Replicates the exact Section 4.2 feature engineering (876,100 x 56) and
Section 4.3 chronological split (80/20 with 48 h purge) to train the winning
HistGradientBoostingClassifier binary (48 h failure) and multiclass (comp1-comp4)
models and export artifacts for the FastAPI/Streamlit application.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight


RANDOM_STATE = 42
HORIZON_HOURS = 48
THRESHOLD_BASE = 0.50
THRESHOLD_ECONOMIC = 0.989
COMPONENT_CLASSES = ["comp1", "comp2", "comp3", "comp4"]

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = PROJECT_ROOT / "Mantenimiento Predictivo"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def build_feature_table(data_dir: Path) -> pd.DataFrame:
    """Reproduce the exact Section 4.2 master table (876,100 x 56) from CSVs."""
    telemetry = pd.read_csv(data_dir / "PdM_telemetry.csv")
    errors = pd.read_csv(data_dir / "PdM_errors.csv")
    maint = pd.read_csv(data_dir / "PdM_maint.csv")
    failures = pd.read_csv(data_dir / "PdM_failures.csv")
    machines = pd.read_csv(data_dir / "PdM_machines.csv")

    for df_tmp in (telemetry, errors, maint, failures):
        df_tmp["datetime"] = pd.to_datetime(df_tmp["datetime"])

    sensor_cols = ["volt", "rotate", "pressure", "vibration"]
    telemetry_clean = (
        telemetry.copy().sort_values(["machineID", "datetime"]).reset_index(drop=True)
    )
    telemetry_clean[sensor_cols] = telemetry_clean.groupby("machineID", sort=False)[
        sensor_cols
    ].ffill()

    master = telemetry_clean.merge(
        machines, on="machineID", how="left", validate="many_to_one"
    )
    master = master.sort_values(["machineID", "datetime"]).reset_index(drop=True)

    errors_hourly = (
        errors.assign(value=1)
        .pivot_table(
            index=["machineID", "datetime"],
            columns="errorID",
            values="value",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    errors_hourly.columns.name = None
    error_cols = sorted(
        [c for c in errors_hourly.columns if c not in ("machineID", "datetime")]
    )
    master = master.merge(
        errors_hourly, on=["machineID", "datetime"], how="left", validate="one_to_one"
    )
    master[error_cols] = master[error_cols].fillna(0).astype(int)

    components = sorted(maint["comp"].dropna().unique().tolist())
    maint_hourly = (
        maint.assign(value=1)
        .pivot_table(
            index=["machineID", "datetime"],
            columns="comp",
            values="value",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    maint_hourly.columns.name = None
    maint_cols = [c for c in components if c in maint_hourly.columns]
    master = master.merge(
        maint_hourly, on=["machineID", "datetime"], how="left", validate="one_to_one"
    )
    master[maint_cols] = master[maint_cols].fillna(0).astype(int)

    for comp in components:
        out = np.full(len(master), np.nan, dtype=float)
        for machine_id, idx in master.groupby("machineID", sort=False).groups.items():
            idx_arr = np.asarray(list(idx))
            times = master.loc[idx_arr, "datetime"].to_numpy(dtype="datetime64[ns]")
            mt = (
                maint.loc[(maint["machineID"] == machine_id) & (maint["comp"] == comp), "datetime"]
                .sort_values()
                .to_numpy(dtype="datetime64[ns]")
            )
            if len(mt) == 0:
                continue
            pos = np.searchsorted(mt, times, side="right") - 1
            valid = pos >= 0
            delta_hours = np.full(len(times), np.nan, dtype=float)
            delta_hours[valid] = (times[valid] - mt[pos[valid]]) / np.timedelta64(1, "h")
            out[idx_arr] = delta_hours

        master[f"hours_since_maint_{comp}"] = out
        master[f"maint_history_known_{comp}"] = (
            master[f"hours_since_maint_{comp}"].notna().astype(int)
        )
        if master[f"hours_since_maint_{comp}"].isna().any():
            master[f"hours_since_maint_{comp}"] = master[
                f"hours_since_maint_{comp}"
            ].fillna(master[f"hours_since_maint_{comp}"].max())

    for sensor in sensor_cols:
        grouped = master.groupby("machineID", sort=False)[sensor]
        for w in (3, 12, 24):
            master[f"{sensor}_mean_{w}h"] = (
                grouped.rolling(window=w, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            master[f"{sensor}_std_{w}h"] = (
                grouped.rolling(window=w, min_periods=2)
                .std()
                .reset_index(level=0, drop=True)
                .fillna(0)
            )

    for err in error_cols:
        master[f"{err}_count_24h"] = (
            master.groupby("machineID", sort=False)[err]
            .rolling(window=24, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
            .astype(int)
        )

    next_failure_time = np.full(len(master), np.datetime64("NaT"), dtype="datetime64[ns]")
    next_failure_comp = np.empty(len(master), dtype=object)
    next_failure_comp[:] = None

    for machine_id, idx in master.groupby("machineID", sort=False).groups.items():
        idx_arr = np.asarray(list(idx))
        obs_times = master.loc[idx_arr, "datetime"].to_numpy(dtype="datetime64[ns]")
        f = failures.loc[failures["machineID"] == machine_id, ["datetime", "failure"]].copy()
        if len(f) == 0:
            continue
        events = (
            f.groupby("datetime")["failure"]
            .agg(lambda x: sorted(set(x)))
            .reset_index()
            .sort_values("datetime")
            .reset_index(drop=True)
        )
        events["failure_label"] = events["failure"].apply(
            lambda comps: comps[0] if len(comps) == 1 else "multiple_failure"
        )
        f_times = events["datetime"].to_numpy(dtype="datetime64[ns]")
        f_comp = events["failure_label"].to_numpy(dtype=object)
        pos = np.searchsorted(f_times, obs_times, side="right")
        valid = pos < len(f_times)
        next_failure_time[idx_arr[valid]] = f_times[pos[valid]]
        next_failure_comp[idx_arr[valid]] = f_comp[pos[valid]]

    master["next_failure_datetime"] = pd.to_datetime(next_failure_time)
    master["next_failure_component"] = next_failure_comp
    master["hours_to_failure"] = (
        master["next_failure_datetime"] - master["datetime"]
    ).dt.total_seconds().div(3600)
    master["target_failure_48h"] = (
        master["hours_to_failure"].gt(0) & master["hours_to_failure"].le(HORIZON_HOURS)
    ).astype(int)
    master["target_component_48h"] = np.where(
        master["target_failure_48h"].eq(1),
        master["next_failure_component"],
        "no_failure",
    )

    data_43 = master.drop(
        columns=["next_failure_datetime", "next_failure_component", "hours_to_failure"]
    ).copy()
    data_43 = data_43.sort_values(["machineID", "datetime"]).reset_index(drop=True)

    assert len(data_43) == 876100 and data_43.shape[1] == 56
    assert int(data_43["target_failure_48h"].sum()) == 33960
    return data_43


def encode_from_train(
    train_raw: pd.DataFrame, other_raw_list: list[pd.DataFrame]
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """One-hot encode `model` on train and align all other splits cleanly."""
    train_enc = pd.get_dummies(train_raw, columns=["model"], dtype=int)
    others = [
        pd.get_dummies(df, columns=["model"], dtype=int).reindex(
            columns=train_enc.columns, fill_value=0
        )
        for df in other_raw_list
    ]
    return train_enc, others


def evaluate_event_policy(
    test_meta_df: pd.DataFrame,
    probs: np.ndarray,
    failures_df: pd.DataFrame,
    threshold: float,
    cost_fn: float = 20.0,
    cost_fp: float = 1.0,
) -> dict[str, float | int]:
    """Replicate Section 4.4 event evaluation with 48 h machine cooldown."""
    work = test_meta_df[["machineID", "datetime"]].copy()
    work["prob"] = probs
    work = work.sort_values(["machineID", "datetime"]).reset_index(drop=True)

    test_min = work["datetime"].min()
    test_max = work["datetime"].max()
    horizon_end = test_max + pd.Timedelta(hours=HORIZON_HOURS)

    f_ev = (
        failures_df.groupby(["machineID", "datetime"])["failure"]
        .count()
        .reset_index()
        .sort_values(["machineID", "datetime"])
    )
    f_eval = f_ev.loc[
        (f_ev["datetime"] > test_min) & (f_ev["datetime"] <= horizon_end)
    ].copy()

    # Fast event matching per machine
    f_by_m = {
        int(mid): grp["datetime"].to_numpy(dtype="datetime64[ns]")
        for mid, grp in f_ev.groupby("machineID")
    }
    f_eval_by_m = {
        int(mid): grp["datetime"].to_numpy(dtype="datetime64[ns]")
        for mid, grp in f_eval.groupby("machineID")
    }

    cooldown_ns = np.timedelta64(HORIZON_HOURS, "h")
    total_int = 0
    justified_int = 0
    false_pos = 0
    interventions_by_m: dict[int, list[np.datetime64]] = {}

    for mid, grp in work.groupby("machineID", sort=False):
        mid_i = int(mid)
        times = grp["datetime"].to_numpy(dtype="datetime64[ns]")
        p_arr = grp["prob"].to_numpy()
        cand_idx = np.flatnonzero(p_arr >= threshold)
        m_ints: list[np.datetime64] = []
        last_t = None
        for idx in cand_idx:
            t = times[idx]
            if last_t is None or (t - last_t) >= cooldown_ns:
                m_ints.append(t)
                last_t = t
        interventions_by_m[mid_i] = m_ints
        f_times = f_by_m.get(mid_i, np.array([], dtype="datetime64[ns]"))
        for t in m_ints:
            total_int += 1
            hit = np.any((f_times > t) & (f_times <= t + cooldown_ns))
            if hit:
                justified_int += 1
            else:
                false_pos += 1

    detected_failures = 0
    missed_failures = 0
    total_failures = 0
    for mid_i, f_times in f_eval_by_m.items():
        m_ints = np.array(interventions_by_m.get(mid_i, []), dtype="datetime64[ns]")
        for ft in f_times:
            total_failures += 1
            if len(m_ints) > 0 and np.any((m_ints >= ft - cooldown_ns) & (m_ints < ft)):
                detected_failures += 1
            else:
                missed_failures += 1

    prec = justified_int / total_int if total_int > 0 else 0.0
    rec = detected_failures / total_failures if total_failures > 0 else 0.0
    f2 = (5 * prec * rec / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0
    total_cost = false_pos * cost_fp + missed_failures * cost_fn
    return {
        "threshold": float(threshold),
        "interventions_total": int(total_int),
        "interventions_justified": int(justified_int),
        "interventions_unnecessary": int(false_pos),
        "failures_evaluated": int(total_failures),
        "failures_detected": int(detected_failures),
        "failures_missed": int(missed_failures),
        "event_precision": round(prec, 4),
        "event_recall": round(rec, 4),
        "event_f2": round(f2, 4),
        "relative_cost": round(float(total_cost), 2),
    }


def main() -> None:
    np.random.seed(RANDOM_STATE)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t0_all = time.perf_counter()

    print(f"Construyendo tabla maestra 4.2 desde {DATA_DIR} ...")
    data_43 = build_feature_table(DATA_DIR)
    failures_raw = pd.read_csv(DATA_DIR / "PdM_failures.csv")
    failures_raw["datetime"] = pd.to_datetime(failures_raw["datetime"])

    # Section 4.3 temporal partition with 48 h purge
    embargo = pd.Timedelta(hours=HORIZON_HOURS)
    dataset_end = data_43["datetime"].max()
    observable_end = dataset_end - embargo
    observable_df = data_43.loc[data_43["datetime"] <= observable_end].copy()

    observable_times = np.sort(observable_df["datetime"].unique())
    split_pos = int(len(observable_times) * 0.80)
    test_start = pd.Timestamp(observable_times[split_pos])
    train_cutoff = test_start - embargo

    train_df = observable_df.loc[observable_df["datetime"] < train_cutoff].copy()
    test_df = observable_df.loc[observable_df["datetime"] >= test_start].copy()

    train_times = np.sort(train_df["datetime"].unique())
    val_pos = int(len(train_times) * 0.80)
    val_start = pd.Timestamp(train_times[val_pos])
    dev_cutoff = val_start - embargo
    dev_df = train_df.loc[train_df["datetime"] < dev_cutoff].copy()
    val_df = train_df.loc[train_df["datetime"] >= val_start].copy()

    assert str(test_start) == "2015-10-18 16:00:00"
    assert len(train_df) == 692200 and len(test_df) == 174300

    target_bin = "target_failure_48h"
    target_multi = "target_component_48h"
    forbidden = {target_bin, target_multi, "datetime", "machineID"}
    feature_cols = [c for c in data_43.columns if c not in forbidden]

    X_train, [X_test, X_dev, X_val] = encode_from_train(
        train_df[feature_cols].copy(),
        [
            test_df[feature_cols].copy(),
            dev_df[feature_cols].copy(),
            val_df[feature_cols].copy(),
        ],
    )
    assert X_train.shape == (692200, 55) and X_test.shape == (174300, 55)

    y_train = train_df[target_bin].astype(int)
    y_test = test_df[target_bin].astype(int)
    w_train = compute_sample_weight(class_weight="balanced", y=y_train)

    print("Entrenando modelo binario ganador del 4.3 (HistGradientBoostingClassifier)...")
    t0_bin = time.perf_counter()
    binary_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.10,
                    max_iter=150,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    binary_model.fit(X_train, y_train, model__sample_weight=w_train)
    train_bin_s = time.perf_counter() - t0_bin

    t0_inf = time.perf_counter()
    prob_test = binary_model.predict_proba(X_test)[:, 1]
    lat_100_ms = (time.perf_counter() - t0_inf) * 1000.0 / (len(X_test) / 100.0)
    pred_test = (prob_test >= THRESHOLD_BASE).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred_test).ravel()

    bin_metrics = {
        "Precision": round(float(precision_score(y_test, pred_test, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, pred_test, zero_division=0)), 4),
        "F2_Score": round(float(fbeta_score(y_test, pred_test, beta=2, zero_division=0)), 4),
        "AUC_PR": round(float(average_precision_score(y_test, prob_test)), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Train_Time_s": round(train_bin_s, 2),
        "Latency_100_machines_ms": round(float(lat_100_ms), 2),
    }
    print(f"Binario Test -> {bin_metrics}")

    # Multiclass component classifier (comp1..comp4)
    train_comp_df = train_df.loc[train_df[target_multi].isin(COMPONENT_CLASSES)].copy()
    test_comp_df = test_df.loc[test_df[target_multi].isin(COMPONENT_CLASSES)].copy()
    dev_comp_df = dev_df.loc[dev_df[target_multi].isin(COMPONENT_CLASSES)].copy()
    val_comp_df = val_df.loc[val_df[target_multi].isin(COMPONENT_CLASSES)].copy()

    X_train_c = X_train.loc[train_comp_df.index]
    X_test_c = X_test.loc[test_comp_df.index]
    X_dev_c = X_dev.loc[dev_comp_df.index]
    X_val_c = X_val.loc[val_comp_df.index]

    y_train_c = train_comp_df[target_multi]
    y_test_c = test_comp_df[target_multi]
    y_dev_c = dev_comp_df[target_multi]
    y_val_c = val_comp_df[target_multi]

    w_dev_c = compute_sample_weight(class_weight="balanced", y=y_dev_c)
    w_train_c = compute_sample_weight(class_weight="balanced", y=y_train_c)

    best_lr = 0.05
    best_ap_val = -np.inf
    for lr_cand in (0.05, 0.10):
        cand_m = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=lr_cand,
                        max_iter=150,
                        max_leaf_nodes=31,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        cand_m.fit(X_dev_c, y_dev_c, model__sample_weight=w_dev_c)
        pv = cand_m.predict_proba(X_val_c)
        yv_bin = label_binarize(y_val_c, classes=cand_m.named_steps["model"].classes_)
        ap_v = float(average_precision_score(yv_bin, pv, average="macro"))
        if ap_v > best_ap_val:
            best_ap_val = ap_v
            best_lr = lr_cand

    print(f"Entrenando modelo multiclase comp1-comp4 (lr={best_lr})...")
    t0_mul = time.perf_counter()
    multi_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=best_lr,
                    max_iter=150,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    multi_model.fit(X_train_c, y_train_c, model__sample_weight=w_train_c)
    train_mul_s = time.perf_counter() - t0_mul

    pred_c = multi_model.predict(X_test_c)
    prob_c = multi_model.predict_proba(X_test_c)
    y_t_bin = label_binarize(y_test_c, classes=multi_model.named_steps["model"].classes_)
    multi_metrics = {
        "Precision_Macro": round(
            float(precision_score(y_test_c, pred_c, average="macro", zero_division=0)), 4
        ),
        "Recall_Macro": round(
            float(recall_score(y_test_c, pred_c, average="macro", zero_division=0)), 4
        ),
        "F2_Macro": round(
            float(fbeta_score(y_test_c, pred_c, beta=2, average="macro", zero_division=0)), 4
        ),
        "AP_Macro": round(
            float(average_precision_score(y_t_bin, prob_c, average="macro")), 4
        ),
        "learning_rate": best_lr,
        "Train_Time_s": round(train_mul_s, 2),
    }
    print(f"Multiclase Test -> {multi_metrics}")

    # Evaluate Section 4.4 event policy for confirmation
    econ_0989 = evaluate_event_policy(test_df, prob_test, failures_raw, threshold=THRESHOLD_ECONOMIC, cost_fn=20.0)
    econ_0945 = evaluate_event_policy(test_df, prob_test, failures_raw, threshold=0.945, cost_fn=50.0)
    econ_0500 = evaluate_event_policy(test_df, prob_test, failures_raw, threshold=THRESHOLD_BASE, cost_fn=20.0)
    print(f"Política 4.4 (0.989, FN/FP=20:1) -> {econ_0989}")
    print(f"Política 4.4 (0.945, FN/FP=50:1) -> {econ_0945}")
    print(f"Política 4.4 (0.500, FN/FP=20:1) -> {econ_0500}")

    # Export artifacts
    bin_path = ARTIFACTS_DIR / "modelo_binario_4_5.joblib"
    mul_path = ARTIFACTS_DIR / "modelo_componentes_4_5.joblib"
    joblib.dump(binary_model, bin_path, compress=3)
    joblib.dump(multi_model, mul_path, compress=3)

    # Compact test dataset for fast prototype serving
    pred_comp_all = multi_model.predict(X_test)
    fleet_df = pd.concat(
        [
            test_df[["datetime", "machineID", "model", target_bin, target_multi]].reset_index(
                drop=True
            ),
            X_test.reset_index(drop=True),
        ],
        axis=1,
    )
    fleet_df["prob_failure_48h"] = prob_test.astype(np.float32)
    fleet_df["pred_component"] = pred_comp_all
    for col in X_test.columns:
        if pd.api.types.is_float_dtype(fleet_df[col]):
            fleet_df[col] = fleet_df[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(fleet_df[col]):
            fleet_df[col] = fleet_df[col].astype(np.int32)
    fleet_df["machineID"] = fleet_df["machineID"].astype(np.int16)
    fleet_df[target_bin] = fleet_df[target_bin].astype(np.int8)

    parquet_path = ARTIFACTS_DIR / "test_fleet_4_5.parquet"
    fleet_df.to_parquet(parquet_path, index=False)

    # Pick rich featured timestamps where multiple machines exceed threshold=0.989
    ts_stats = (
        fleet_df.assign(
            is_red=fleet_df["prob_failure_48h"] >= THRESHOLD_ECONOMIC,
            is_amber=(fleet_df["prob_failure_48h"] >= THRESHOLD_BASE)
            & (fleet_df["prob_failure_48h"] < THRESHOLD_ECONOMIC),
        )
        .groupby("datetime")
        .agg(
            red_count=("is_red", "sum"),
            amber_count=("is_amber", "sum"),
            max_prob=("prob_failure_48h", "max"),
            true_failures=("target_failure_48h", "sum"),
        )
        .reset_index()
        .sort_values(["red_count", "amber_count", "max_prob"], ascending=False)
    )
    # Pick well-spaced dates with rich multi-machine alerts for shift solver demo
    featured = []
    seen_days = set()
    for _, row in ts_stats.iterrows():
        day_key = row["datetime"].strftime("%Y-%m-%d")
        if day_key in seen_days:
            continue
        if int(row["red_count"]) >= 2:
            seen_days.add(day_key)
            featured.append(
                {
                    "timestamp": row["datetime"].strftime("%Y-%m-%d %H:%M:%S"),
                    "red_count": int(row["red_count"]),
                    "amber_count": int(row["amber_count"]),
                    "true_failures": int(row["true_failures"]),
                    "label": (
                        f"{row['datetime'].strftime('%d/%m/%Y %H:%M')} — "
                        f"{int(row['red_count'])} en rojo, {int(row['amber_count'])} en ámbar"
                    ),
                }
            )
        if len(featured) >= 10:
            break

    # Verify SHAP compatibility on an actual red-alert row before finishing
    import shap

    explainer = shap.TreeExplainer(binary_model.named_steps["model"])
    red_idx = int(np.argmax(prob_test))
    x_sample = binary_model.named_steps["imputer"].transform(X_test.iloc[red_idx : red_idx + 1])
    t0_shap = time.perf_counter()
    sv = explainer.shap_values(x_sample)
    shap_1row_ms = (time.perf_counter() - t0_shap) * 1000.0
    sv_arr = np.asarray(sv)
    assert not np.isnan(sv_arr).any(), "SHAP returned NaNs!"
    print(f"SHAP TreeExplainer verificado OK (shape={sv_arr.shape}, latency={shap_1row_ms:.2f} ms).")

    metadata = {
        "random_state": RANDOM_STATE,
        "horizon_hours": HORIZON_HOURS,
        "threshold_default_economic": THRESHOLD_ECONOMIC,
        "threshold_amber": THRESHOLD_BASE,
        "feature_names": list(X_train.columns),
        "component_classes": list(multi_model.named_steps["model"].classes_),
        "test_start": fleet_df["datetime"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "test_end": fleet_df["datetime"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "test_rows": int(len(fleet_df)),
        "binary_metrics": bin_metrics,
        "multiclass_metrics": multi_metrics,
        "shap_1row_ms": round(float(shap_1row_ms), 2),
        "economic_policy_ref_0989": econ_0989,
        "economic_policy_ref_0945_fn50": econ_0945,
        "economic_policy_base_0500": econ_0500,
        "featured_timestamps": featured,
    }
    meta_path = ARTIFACTS_DIR / "metadata_4_5.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(
        f"Artefactos exportados en {ARTIFACTS_DIR} en {time.perf_counter() - t0_all:.1f} s."
    )


if __name__ == "__main__":
    main()
