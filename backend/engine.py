"""Core inference, XAI (SHAP), counterfactual, and PuLP shift-solver engine."""

from __future__ import annotations

import json
import math
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pulp
import shap


BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

SENSORS = ["volt", "rotate", "pressure", "vibration"]
SENSOR_UNITS = {
    "volt": "V",
    "rotate": "RPM",
    "pressure": "psi",
    "vibration": "mm/s",
}
SENSOR_NAMES_ES = {
    "volt": "Voltaje",
    "rotate": "Velocidad de rotación",
    "pressure": "Presión",
    "vibration": "Vibración",
}
HORIZON_HOURS = 48


def _build_feature_labels_es() -> dict[str, str]:
    labels: dict[str, str] = {
        "volt": "Voltaje instantáneo (V)",
        "rotate": "Velocidad de rotación (RPM)",
        "pressure": "Presión instantánea (psi)",
        "vibration": "Vibración instantánea (mm/s)",
        "age": "Antigüedad de la máquina (años)",
    }
    for i in range(1, 6):
        labels[f"error{i}"] = f"Aviso horario error{i}"
        labels[f"error{i}_count_24h"] = f"Avisos error{i} (últimas 24 h)"
    for i in range(1, 5):
        labels[f"comp{i}"] = f"Cambio en la hora (comp{i})"
        labels[f"hours_since_maint_comp{i}"] = f"Horas desde último cambio de comp{i}"
        labels[f"maint_history_known_comp{i}"] = f"Historial mantenimiento conocido (comp{i})"
        labels[f"model_model{i}"] = f"Tipo constructivo: model{i}"
    for s in SENSORS:
        s_es = SENSOR_NAMES_ES[s]
        for w in (3, 12, 24):
            labels[f"{s}_mean_{w}h"] = f"{s_es} medio ({w} h)"
            labels[f"{s}_std_{w}h"] = f"Inestabilidad {s_es.lower()} ({w} h)"
    return labels


FEATURE_LABELS_ES = _build_feature_labels_es()


def classify_status(prob: float, threshold: float = 0.989, amber_threshold: float = 0.50) -> str:
    """Map failure probability to plant traffic-light status."""
    if prob >= threshold:
        return "ROJO"
    if prob >= amber_threshold:
        return "AMBAR"
    return "VERDE"


class PredictiveMaintenanceEngine:
    """In-memory inference, SHAP local XAI, counterfactuals, and PuLP shift solver."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        with open(artifacts_dir / "metadata_4_5.json", "r", encoding="utf-8") as f:
            self.metadata: dict[str, Any] = json.load(f)

        self.feature_names: list[str] = list(self.metadata["feature_names"])
        self.component_classes: list[str] = list(self.metadata["component_classes"])
        self.default_threshold: float = float(self.metadata.get("threshold_default_economic", 0.989))
        self.default_amber: float = float(self.metadata.get("threshold_amber", 0.50))

        self.binary_model = joblib.load(artifacts_dir / "modelo_binario_4_5.joblib")
        self.multi_model = joblib.load(artifacts_dir / "modelo_componentes_4_5.joblib")

        self.fleet_df: pd.DataFrame = pd.read_parquet(artifacts_dir / "test_fleet_4_5.parquet")
        self.fleet_df["datetime"] = pd.to_datetime(self.fleet_df["datetime"])
        self.fleet_df["datetime_str"] = self.fleet_df["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")

        self.failures_df: pd.DataFrame = pd.read_csv(artifacts_dir / "PdM_failures_ref.csv")
        self.failures_df["datetime"] = pd.to_datetime(self.failures_df["datetime"])

        # Fast index caches (< 1 ms queries)
        self._ts_indices: dict[str, np.ndarray] = {
            ts: idx.to_numpy()
            for ts, idx in self.fleet_df.groupby("datetime_str", sort=False).groups.items()
        }
        self._machine_indices: dict[int, np.ndarray] = {}
        for mid, idx in self.fleet_df.groupby("machineID", sort=False).groups.items():
            sub_idx = idx.to_numpy()
            order = np.argsort(self.fleet_df["datetime"].to_numpy()[sub_idx])
            self._machine_indices[int(mid)] = sub_idx[order]

        self.available_timestamps: list[str] = sorted(self._ts_indices.keys())
        self.default_timestamp: str = (
            self.metadata["featured_timestamps"][0]["timestamp"]
            if self.metadata.get("featured_timestamps")
            else self.available_timestamps[-1]
        )

        # Initialize SHAP TreeExplainer once on both HistGradientBoostingClassifiers
        self._imputer = self.binary_model.named_steps["imputer"]
        self._hgb_binary = self.binary_model.named_steps["model"]
        self.explainer = shap.TreeExplainer(self._hgb_binary)

        self._multi_imputer = self.multi_model.named_steps["imputer"]
        self._hgb_multi = self.multi_model.named_steps["model"]
        self.multi_explainer = shap.TreeExplainer(self._hgb_multi)

        # Warm up sklearn/OpenMP threadpools and SHAP so first user request runs fast
        self._predict_batch(self.fleet_df.iloc[:100])
        self.compute_local_shap(self.fleet_df.iloc[:1])
        self.compute_component_shap(self.fleet_df.iloc[:1], self.component_classes[0])

    def _resolve_timestamp(self, timestamp: str | None) -> str:
        ts = self.default_timestamp if not timestamp else timestamp.strip()
        if ts not in self._ts_indices:
            raise KeyError(
                f"Timestamp '{ts}' fuera del periodo de prueba ({self.metadata['test_start']} a {self.metadata['test_end']})."
            )
        return ts

    def _get_machine_row(self, machine_id: int, timestamp: str) -> pd.DataFrame:
        if machine_id < 1 or machine_id > 100 or machine_id not in self._machine_indices:
            raise KeyError(f"machineID={machine_id} no encontrado (rango válido: 1 a 100).")
        ts_idx = self._ts_indices[timestamp]
        sub = self.fleet_df.iloc[ts_idx]
        row = sub.loc[sub["machineID"] == machine_id]
        if row.empty:
            raise KeyError(f"Sin registro para machineID={machine_id} en {timestamp}.")
        return row.iloc[[0]]

    def _predict_batch(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        probs = self.binary_model.predict_proba(X[self.feature_names])[:, 1]
        comp_probs = self.multi_model.predict_proba(X[self.feature_names])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return probs, comp_probs, float(latency_ms)

    def get_fleet_status(
        self,
        timestamp: str | None = None,
        threshold: float = 0.989,
        amber_threshold: float = 0.50,
    ) -> dict[str, Any]:
        ts = self._resolve_timestamp(timestamp)
        idx = self._ts_indices[ts]
        slice_df = self.fleet_df.iloc[idx].reset_index(drop=True)

        probs, comp_probs, latency_ms = self._predict_batch(slice_df)
        classes = list(self.multi_model.named_steps["model"].classes_)

        machines_out = []
        red_count = amber_count = green_count = 0
        for i in range(len(slice_df)):
            row = slice_df.iloc[i]
            p = round(float(probs[i]), 6)
            status = classify_status(p, threshold=threshold, amber_threshold=amber_threshold)
            if status == "ROJO":
                red_count += 1
            elif status == "AMBAR":
                amber_count += 1
            else:
                green_count += 1

            cp_map = {classes[j]: round(float(comp_probs[i, j]), 4) for j in range(len(classes))}
            top_comp = max(cp_map.items(), key=lambda kv: kv[1])[0]

            machines_out.append(
                {
                    "machine_id": int(row["machineID"]),
                    "model": str(row["model"]),
                    "age": int(row["age"]),
                    "prob_failure_48h": p,
                    "status": status,
                    "top_component": top_comp,
                    "component_probs": cp_map,
                    "volt": round(float(row["volt"]), 2),
                    "rotate": round(float(row["rotate"]), 2),
                    "pressure": round(float(row["pressure"]), 2),
                    "vibration": round(float(row["vibration"]), 2),
                    "hours_since_maint_comp1": round(float(row["hours_since_maint_comp1"]), 1),
                    "hours_since_maint_comp2": round(float(row["hours_since_maint_comp2"]), 1),
                    "hours_since_maint_comp3": round(float(row["hours_since_maint_comp3"]), 1),
                    "hours_since_maint_comp4": round(float(row["hours_since_maint_comp4"]), 1),
                    "actual_failure_48h": int(row["target_failure_48h"]),
                    "actual_component_48h": str(row["target_component_48h"]),
                }
            )

        machines_out.sort(key=lambda m: (-m["prob_failure_48h"], m["machine_id"]))

        return {
            "timestamp": ts,
            "threshold": float(threshold),
            "amber_threshold": float(amber_threshold),
            "total_machines": len(machines_out),
            "red_count": red_count,
            "amber_count": amber_count,
            "green_count": green_count,
            "latency_ms": round(latency_ms, 2),
            "machines": machines_out,
        }

    def compute_local_shap(self, X_row: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
        """Compute deterministic local SHAP values for the positive failure class."""
        t0 = time.perf_counter()
        X_imp = self._imputer.transform(X_row[self.feature_names])
        sv = self.explainer.shap_values(X_imp)
        shap_ms = (time.perf_counter() - t0) * 1000.0

        if isinstance(sv, list):
            vals = np.asarray(sv[1])[0]
        else:
            sv_arr = np.asarray(sv)
            if sv_arr.ndim == 3:
                vals = sv_arr[0, :, 1]
            elif sv_arr.ndim == 2:
                vals = sv_arr[0]
            else:
                vals = sv_arr.reshape(-1)

        vals = vals[: len(self.feature_names)]
        ev = self.explainer.expected_value
        if isinstance(ev, (list, tuple, np.ndarray)) and np.asarray(ev).size >= 2:
            base_val = float(np.asarray(ev).reshape(-1)[1])
        else:
            base_val = float(np.asarray(ev).reshape(-1)[0])

        factors = []
        raw_vals = X_row[self.feature_names].iloc[0]
        for idx, feat in enumerate(self.feature_names):
            sval = float(vals[idx])
            if not math.isfinite(sval):
                sval = 0.0
            factors.append(
                {
                    "feature": feat,
                    "label_es": FEATURE_LABELS_ES.get(feat, feat),
                    "value": round(float(raw_vals[feat]), 3),
                    "shap_value": round(sval, 4),
                    "abs_shap": abs(sval),
                    "direction": "Aumenta riesgo" if sval >= 0 else "Reduce riesgo",
                }
            )

        factors.sort(key=lambda item: item["abs_shap"], reverse=True)
        top_factors = [{k: v for k, v in f.items() if k != "abs_shap"} for f in factors[:top_n]]

        return {
            "base_value": round(base_val, 4),
            "shap_sum": round(float(np.sum(vals)), 4),
            "shap_ms": round(float(shap_ms), 2),
            "top_factors": top_factors,
        }

    def compute_component_shap(
        self, X_row: pd.DataFrame, target_component: str, top_n: int = 10
    ) -> dict[str, Any]:
        """Compute deterministic local SHAP values for the diagnosed component class."""
        t0 = time.perf_counter()
        classes = list(self._hgb_multi.classes_)
        cls_idx = classes.index(target_component) if target_component in classes else 0
        X_imp = self._multi_imputer.transform(X_row[self.feature_names])
        sv = self.multi_explainer.shap_values(X_imp)
        shap_ms = (time.perf_counter() - t0) * 1000.0

        if isinstance(sv, list):
            vals = np.asarray(sv[cls_idx])[0]
        else:
            sv_arr = np.asarray(sv)
            if sv_arr.ndim == 3:
                vals = sv_arr[0, :, cls_idx]
            elif sv_arr.ndim == 2:
                vals = sv_arr[0]
            else:
                vals = sv_arr.reshape(-1)

        vals = vals[: len(self.feature_names)]
        ev = self.multi_explainer.expected_value
        ev_arr = np.asarray(ev).reshape(-1)
        base_val = float(ev_arr[cls_idx]) if ev_arr.size > cls_idx else float(ev_arr[0])

        factors = []
        raw_vals = X_row[self.feature_names].iloc[0]
        for idx, feat in enumerate(self.feature_names):
            sval = float(vals[idx])
            if not math.isfinite(sval):
                sval = 0.0
            factors.append(
                {
                    "feature": feat,
                    "label_es": FEATURE_LABELS_ES.get(feat, feat),
                    "value": round(float(raw_vals[feat]), 3),
                    "shap_value": round(sval, 4),
                    "abs_shap": abs(sval),
                    "direction": (
                        f"Apunta a {target_component}" if sval >= 0 else f"Descarta {target_component}"
                    ),
                }
            )

        factors.sort(key=lambda item: item["abs_shap"], reverse=True)
        top_factors = [{k: v for k, v in f.items() if k != "abs_shap"} for f in factors[:top_n]]

        return {
            "target_component": target_component,
            "base_value": round(base_val, 4),
            "shap_sum": round(float(np.sum(vals)), 4),
            "shap_ms": round(float(shap_ms), 2),
            "top_factors": top_factors,
        }

    def _build_sensor_series(
        self, machine_id: int, timestamp: str, history_hours: int = 72
    ) -> dict[str, Any]:
        ts_dt = pd.Timestamp(timestamp)
        m_df = self.fleet_df.iloc[self._machine_indices[machine_id]]

        hist_start = ts_dt - pd.Timedelta(hours=history_hours)
        hist_df = m_df.loc[(m_df["datetime"] >= hist_start) & (m_df["datetime"] <= ts_dt)]
        fut_end = ts_dt + pd.Timedelta(hours=24)
        fut_df = m_df.loc[(m_df["datetime"] > ts_dt) & (m_df["datetime"] <= fut_end)]

        hist_timestamps = hist_df["datetime"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        future_horizon_ts = [
            (ts_dt + pd.Timedelta(hours=h)).strftime("%Y-%m-%d %H:%M") for h in range(1, 25)
        ]
        actual_fut_map = dict(
            zip(fut_df["datetime"].dt.strftime("%Y-%m-%d %H:%M"), range(len(fut_df)))
        )

        sensors_payload: dict[str, Any] = {}
        min_floors = {"volt": 6.0, "rotate": 20.0, "pressure": 4.5, "vibration": 2.5}

        for s in SENSORS:
            hist_vals = [round(float(v), 2) for v in hist_df[s].to_numpy()]
            arr = hist_df[s].to_numpy(dtype=float)
            anchor_ma12 = float(np.mean(arr[-min(12, len(arr)) :]))
            recent_6 = float(np.mean(arr[-min(6, len(arr)) :]))
            prior_12 = float(np.mean(arr[-min(18, len(arr)) : -min(6, len(arr))])) if len(arr) > 6 else recent_6
            hourly_slope = (recent_6 - prior_12) / 12.0

            diffs = np.diff(arr[-min(25, len(arr)) :]) if len(arr) >= 4 else np.array([min_floors[s]])
            sigma = max(float(np.std(diffs)), float(hist_df[f"{s}_std_12h"].iloc[-1]) * 0.45, min_floors[s])

            p50_list: list[float] = []
            p10_list: list[float] = []
            p90_list: list[float] = []
            cur = anchor_ma12
            for h in range(1, 25):
                # Damped local trend + P10-P90 uncertainty cone
                cur = max(0.0, cur + hourly_slope * (0.85 ** (h - 1)))
                band = 1.2816 * sigma * math.sqrt(h / 4.0)
                p50 = round(cur, 2)
                p10 = round(max(0.0, cur - band), 2)
                p90 = round(max(p50, cur + band), 2)
                if p10 > p50:
                    p10 = p50
                p50_list.append(p50)
                p10_list.append(p10)
                p90_list.append(p90)

            actual_fut_vals: list[float | None] = []
            fut_col = fut_df[s].to_numpy(dtype=float)
            for f_ts in future_horizon_ts:
                if f_ts in actual_fut_map:
                    actual_fut_vals.append(round(float(fut_col[actual_fut_map[f_ts]]), 2))
                else:
                    actual_fut_vals.append(None)

            sensors_payload[s] = {
                "label_es": SENSOR_NAMES_ES[s],
                "unit": SENSOR_UNITS[s],
                "history_values": hist_vals,
                "forecast_p10": p10_list,
                "forecast_p50": p50_list,
                "forecast_p90": p90_list,
                "actual_future_values": actual_fut_vals,
            }

        return {
            "history_timestamps": hist_timestamps,
            "forecast_timestamps": future_horizon_ts,
            "forecast_note": (
                "Proyección ligera CPU (banda P10–P90); sustituible por Chronos-Bolt / MOIRAI 1.1 "
                "en GPU según Apartado 4.3.3."
            ),
            "sensors": sensors_payload,
        }

    def get_machine_detail(
        self,
        machine_id: int,
        timestamp: str | None = None,
        threshold: float = 0.989,
        amber_threshold: float = 0.50,
        history_hours: int = 72,
    ) -> dict[str, Any]:
        ts = self._resolve_timestamp(timestamp)
        row = self._get_machine_row(machine_id, ts)
        probs, comp_probs, latency_ms = self._predict_batch(row)

        p = float(probs[0])
        status = classify_status(p, threshold=threshold, amber_threshold=amber_threshold)
        classes = list(self.multi_model.named_steps["model"].classes_)
        cp_map = {classes[j]: round(float(comp_probs[0, j]), 4) for j in range(len(classes))}
        top_comp = max(cp_map.items(), key=lambda kv: kv[1])[0]

        shap_info = self.compute_local_shap(row, top_n=10)
        shap_comp_info = self.compute_component_shap(row, top_comp, top_n=10)
        telemetry_info = self._build_sensor_series(machine_id, ts, history_hours=history_hours)

        r0 = row.iloc[0]
        return {
            "machine_id": int(machine_id),
            "timestamp": ts,
            "model": str(r0["model"]),
            "age": int(r0["age"]),
            "prob_failure_48h": round(p, 4),
            "status": status,
            "threshold": float(threshold),
            "top_component": top_comp,
            "component_probs": cp_map,
            "actual_failure_48h": int(r0["target_failure_48h"]),
            "actual_component_48h": str(r0["target_component_48h"]),
            "latency_ms": round(latency_ms, 2),
            "maintenance_hours": {
                f"comp{i}": round(float(r0[f"hours_since_maint_comp{i}"]), 1) for i in range(1, 5)
            },
            "recent_errors_24h": {
                f"error{i}": int(r0[f"error{i}_count_24h"]) for i in range(1, 6)
            },
            "shap": shap_info,
            "shap_component": shap_comp_info,
            "telemetry": telemetry_info,
        }

    def _apply_counterfactual_edits(
        self,
        row: pd.DataFrame,
        replace_comps: list[str],
        clear_errors: bool,
        sensor_deltas: dict[str, float] | None,
    ) -> tuple[pd.DataFrame, list[str]]:
        mod = row.copy()
        changes: list[str] = []

        for comp in replace_comps:
            if comp not in self.component_classes:
                raise ValueError(f"Componente inválido '{comp}'. Válidos: {self.component_classes}")
            col_h = f"hours_since_maint_{comp}"
            prev_h = float(mod[col_h].iloc[0])
            mod[col_h] = 0.0
            mod[comp] = 1
            changes.append(f"Sustituir {comp} (horas reiniciadas de {prev_h:.0f} h a 0 h)")

        if clear_errors:
            cleared = 0
            for i in range(1, 6):
                cleared += int(mod[f"error{i}_count_24h"].iloc[0])
                mod[f"error{i}"] = 0
                mod[f"error{i}_count_24h"] = 0
            changes.append(f"Limpiar avisos recientes de las últimas 24 h ({cleared} avisos a 0)")

        if sensor_deltas:
            for s, delta in sensor_deltas.items():
                if s not in SENSORS:
                    raise ValueError(f"Sensor inválido '{s}'. Válidos: {SENSORS}")
                d_val = float(delta)
                if abs(d_val) < 1e-6:
                    continue
                mod[s] = max(0.0, float(mod[s].iloc[0]) + d_val)
                for w in (3, 12, 24):
                    col_m = f"{s}_mean_{w}h"
                    mod[col_m] = max(0.0, float(mod[col_m].iloc[0]) + d_val)
                    if d_val < 0:
                        # Slight stabilization when damping excessive oscillation
                        mod[f"{s}_std_{w}h"] = float(mod[f"{s}_std_{w}h"].iloc[0]) * 0.75
                sign = "+" if d_val > 0 else ""
                changes.append(f"Ajustar {SENSOR_NAMES_ES[s].lower()} ({sign}{d_val:.1f} {SENSOR_UNITS[s]})")

        return mod, changes

    def simulate_counterfactual(
        self,
        machine_id: int,
        timestamp: str | None = None,
        replace_comps: list[str] | None = None,
        clear_errors: bool = False,
        sensor_deltas: dict[str, float] | None = None,
        threshold: float = 0.989,
        amber_threshold: float = 0.50,
    ) -> dict[str, Any]:
        ts = self._resolve_timestamp(timestamp)
        row = self._get_machine_row(machine_id, ts)

        p_before_arr, cp_before_arr, _ = self._predict_batch(row)
        p_before = float(p_before_arr[0])
        status_before = classify_status(p_before, threshold=threshold, amber_threshold=amber_threshold)

        mod, changes = self._apply_counterfactual_edits(
            row, replace_comps or [], clear_errors, sensor_deltas
        )
        p_after_arr, cp_after_arr, lat_ms = self._predict_batch(mod)
        p_after = float(p_after_arr[0])
        status_after = classify_status(p_after, threshold=threshold, amber_threshold=amber_threshold)
        reduction_pct = ((p_before - p_after) / p_before * 100.0) if p_before > 1e-9 else 0.0

        classes = list(self.multi_model.named_steps["model"].classes_)
        cp_after_map = {classes[j]: round(float(cp_after_arr[0, j]), 4) for j in range(len(classes))}

        # Automatic minimal workshop counterfactual recommendation
        best_single = None
        for comp in self.component_classes:
            cand_df, _ = self._apply_counterfactual_edits(row, [comp], False, None)
            p_cand = float(self.binary_model.predict_proba(cand_df[self.feature_names])[0, 1])
            st_cand = classify_status(p_cand, threshold=threshold, amber_threshold=amber_threshold)
            item = {
                "replace_comp": comp,
                "clear_errors": False,
                "prob_after": round(p_cand, 4),
                "status_after": st_cand,
                "risk_reduction_pct": round(((p_before - p_cand) / p_before * 100.0) if p_before > 1e-9 else 0.0, 2),
                "reaches_green": st_cand == "VERDE",
            }
            if best_single is None or p_cand < best_single["prob_after"]:
                best_single = item

        # Also check best single + clearing errors if single replacement alone didn't reach VERDE
        best_action = best_single
        if best_single and not best_single["reaches_green"]:
            comp = best_single["replace_comp"]
            cand_df2, _ = self._apply_counterfactual_edits(row, [comp], True, None)
            p_cand2 = float(self.binary_model.predict_proba(cand_df2[self.feature_names])[0, 1])
            st_cand2 = classify_status(p_cand2, threshold=threshold, amber_threshold=amber_threshold)
            if p_cand2 < best_single["prob_after"] - 0.05:
                best_action = {
                    "replace_comp": comp,
                    "clear_errors": True,
                    "prob_after": round(p_cand2, 4),
                    "status_after": st_cand2,
                    "risk_reduction_pct": round(((p_before - p_cand2) / p_before * 100.0) if p_before > 1e-9 else 0.0, 2),
                    "reaches_green": st_cand2 == "VERDE",
                }

        assert best_action is not None
        extra_txt = " y resolver avisos recientes" if best_action["clear_errors"] else ""
        best_action["summary_es"] = (
            f"Sustituir {best_action['replace_comp']}{extra_txt}: "
            f"el riesgo pasa de {p_before * 100:.1f}% ({status_before}) "
            f"a {best_action['prob_after'] * 100:.1f}% ({best_action['status_after']})."
        )

        return {
            "machine_id": int(machine_id),
            "timestamp": ts,
            "prob_before": round(p_before, 4),
            "status_before": status_before,
            "prob_after": round(p_after, 4),
            "status_after": status_after,
            "risk_reduction_pct": round(reduction_pct, 2),
            "changes_applied": changes,
            "component_probs_after": cp_after_map,
            "latency_ms": round(lat_ms, 2),
            "auto_recommendation": best_action,
        }

    def optimize_shift_schedule(
        self,
        timestamp: str | None = None,
        max_technicians: int = 3,
        cost_fn: float = 20.0,
        cost_fp: float = 1.0,
        threshold: float = 0.989,
        amber_threshold: float = 0.50,
        min_prob_candidate: float = 0.15,
    ) -> dict[str, Any]:
        """Solve shift intervention allocation under workshop capacity K using PuLP MILP."""
        if max_technicians < 0:
            raise ValueError("max_technicians debe ser >= 0.")
        if cost_fn <= 0 or cost_fp <= 0:
            raise ValueError("Los costes cost_fn y cost_fp deben ser > 0.")

        fleet = self.get_fleet_status(
            timestamp=timestamp, threshold=threshold, amber_threshold=amber_threshold
        )
        ts = fleet["timestamp"]
        candidates = [
            m for m in fleet["machines"] if m["prob_failure_48h"] >= min_prob_candidate
        ]

        t0 = time.perf_counter()
        prob_milp = pulp.LpProblem("Planificacion_Turno_PdM", pulp.LpMinimize)
        x = {
            m["machine_id"]: pulp.LpVariable(f"intervenir_m{m['machine_id']}", cat="Binary")
            for m in candidates
        }

        if candidates:
            prob_milp += pulp.lpSum(
                [
                    x[m["machine_id"]] * cost_fp
                    + (1 - x[m["machine_id"]]) * m["prob_failure_48h"] * cost_fn
                    for m in candidates
                ]
            )
            prob_milp += (
                pulp.lpSum([x[m["machine_id"]] for m in candidates]) <= int(max_technicians),
                "Capacidad_Taller",
            )
            prob_milp.solve(pulp.PULP_CBC_CMD(msg=False))
            solver_status = pulp.LpStatus[prob_milp.status]
        else:
            solver_status = "Optimal"

        solver_time_ms = (time.perf_counter() - t0) * 1000.0

        selected_orders = []
        deferred_alerts = []
        cost_no_action = 0.0
        cost_optimal = 0.0

        for m in candidates:
            p = m["prob_failure_48h"]
            expected_fail_cost = p * cost_fn
            expected_savings = expected_fail_cost - cost_fp
            cost_no_action += expected_fail_cost

            is_sel = bool(candidates and pulp.value(x[m["machine_id"]]) is not None and pulp.value(x[m["machine_id"]]) > 0.5)
            item = {
                "machine_id": m["machine_id"],
                "model": m["model"],
                "prob_failure_48h": p,
                "status": m["status"],
                "recommended_component": m["top_component"],
                "expected_fail_cost": round(expected_fail_cost, 2),
                "intervention_cost": round(float(cost_fp), 2),
                "expected_net_savings": round(expected_savings, 2),
            }
            if is_sel:
                cost_optimal += cost_fp
                selected_orders.append(item)
            else:
                cost_optimal += expected_fail_cost
                if m["status"] in ("ROJO", "AMBAR") or expected_savings > 0:
                    deferred_alerts.append(item)

        selected_orders.sort(key=lambda r: (-r["expected_net_savings"], -r["prob_failure_48h"]))
        for rank, order in enumerate(selected_orders, start=1):
            order["priority_rank"] = rank
        deferred_alerts.sort(key=lambda r: -r["prob_failure_48h"])

        saved = max(0.0, cost_no_action - cost_optimal)
        red_pct = (saved / cost_no_action * 100.0) if cost_no_action > 1e-9 else 0.0

        return {
            "timestamp": ts,
            "solver_status": solver_status,
            "solver_time_ms": round(float(solver_time_ms), 2),
            "max_technicians": int(max_technicians),
            "cost_fn": float(cost_fn),
            "cost_fp": float(cost_fp),
            "candidates_evaluated": len(candidates),
            "selected_count": len(selected_orders),
            "deferred_count": len(deferred_alerts),
            "expected_cost_no_action": round(cost_no_action, 2),
            "expected_cost_optimal": round(cost_optimal, 2),
            "expected_cost_saved": round(saved, 2),
            "expected_cost_reduction_pct": round(red_pct, 2),
            "selected_orders": selected_orders,
            "deferred_alerts": deferred_alerts,
        }

    def _evaluate_events_for_threshold(
        self, threshold: float, cost_fn: float, cost_fp: float
    ) -> dict[str, Any]:
        work = self.fleet_df[["machineID", "datetime", "prob_failure_48h"]].copy()
        work = work.sort_values(["machineID", "datetime"]).reset_index(drop=True)

        test_min = work["datetime"].min()
        test_max = work["datetime"].max()
        horizon_end = test_max + pd.Timedelta(hours=HORIZON_HOURS)

        f_ev = (
            self.failures_df.groupby(["machineID", "datetime"])["failure"]
            .count()
            .reset_index()
            .sort_values(["machineID", "datetime"])
        )
        f_eval = f_ev.loc[(f_ev["datetime"] > test_min) & (f_ev["datetime"] <= horizon_end)]

        f_by_m = {
            int(mid): grp["datetime"].to_numpy(dtype="datetime64[ns]")
            for mid, grp in f_ev.groupby("machineID")
        }
        f_eval_by_m = {
            int(mid): grp["datetime"].to_numpy(dtype="datetime64[ns]")
            for mid, grp in f_eval.groupby("machineID")
        }

        cooldown_ns = np.timedelta64(HORIZON_HOURS, "h")
        total_int = justified_int = false_pos = 0
        interventions_by_m: dict[int, list[np.datetime64]] = {}

        for mid, grp in work.groupby("machineID", sort=False):
            mid_i = int(mid)
            times = grp["datetime"].to_numpy(dtype="datetime64[ns]")
            p_arr = grp["prob_failure_48h"].to_numpy()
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
                if np.any((f_times > t) & (f_times <= t + cooldown_ns)):
                    justified_int += 1
                else:
                    false_pos += 1

        detected_failures = missed_failures = total_failures = 0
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

    def evaluate_economic_policy(
        self, cost_fn: float = 20.0, cost_fp: float = 1.0, threshold: float = 0.989
    ) -> dict[str, Any]:
        """Compare calibrated economic threshold vs 0.50 baseline on 48 h events."""
        if cost_fn <= 0 or cost_fp <= 0:
            raise ValueError("cost_fn y cost_fp deben ser > 0.")
        calibrated = self._evaluate_events_for_threshold(threshold, cost_fn, cost_fp)
        baseline = self._evaluate_events_for_threshold(0.50, cost_fn, cost_fp)
        c_base = baseline["relative_cost"]
        c_cal = calibrated["relative_cost"]
        red_pct = ((c_base - c_cal) / c_base * 100.0) if c_base > 0 else 0.0
        return {
            "cost_fn": float(cost_fn),
            "cost_fp": float(cost_fp),
            "ratio_fn_fp": round(float(cost_fn / cost_fp), 2),
            "calibrated_policy": calibrated,
            "baseline_050_policy": baseline,
            "cost_reduction_vs_050_pct": round(red_pct, 2),
        }

    def predict_raw(
        self,
        features: dict[str, float],
        threshold: float = 0.989,
        amber_threshold: float = 0.50,
    ) -> dict[str, Any]:
        """Run live CPU inference from an external feature dictionary (ERP/CMMS)."""
        missing_core = [k for k in ("volt", "rotate", "pressure", "vibration") if k not in features]
        if missing_core:
            raise ValueError(f"Faltan sensores obligatorios en features: {missing_core}")

        row_data = {col: float(features.get(col, 0.0)) for col in self.feature_names}
        X_in = pd.DataFrame([row_data], columns=self.feature_names)
        probs, comp_probs, latency_ms = self._predict_batch(X_in)
        p = float(probs[0])
        classes = list(self.multi_model.named_steps["model"].classes_)
        cp_map = {classes[j]: round(float(comp_probs[0, j]), 4) for j in range(len(classes))}
        top_comp = max(cp_map.items(), key=lambda kv: kv[1])[0]

        return {
            "prob_failure_48h": round(p, 4),
            "status": classify_status(p, threshold=threshold, amber_threshold=amber_threshold),
            "threshold": float(threshold),
            "top_component": top_comp,
            "component_probs": cp_map,
            "latency_ms": round(latency_ms, 2),
        }


@lru_cache(maxsize=1)
def get_engine() -> PredictiveMaintenanceEngine:
    """Return cached singleton instance of the predictive maintenance engine."""
    return PredictiveMaintenanceEngine()
