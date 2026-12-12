"""Automated verification suite for Section 4.5 FastAPI backend & engine."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from fastapi.testclient import TestClient

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.api import app  # noqa: E402


client = TestClient(app)


def test_health_and_metadata() -> None:
    resp_h = client.get("/api/v1/health")
    assert resp_h.status_code == 200
    h = resp_h.json()
    assert h["status"] == "ok"
    assert h["models_loaded"] is True
    assert h["feature_count"] == 55
    assert h["test_rows"] == 174300
    assert h["default_threshold"] == 0.989

    resp_m = client.get("/api/v1/metadata")
    assert resp_m.status_code == 200
    meta = resp_m.json()
    assert len(meta["feature_names"]) == 55
    assert meta["binary_metrics"]["F2_Score"] >= 0.92
    assert meta["binary_metrics"]["AUC_PR"] >= 0.97
    assert meta["multiclass_metrics"]["F2_Macro"] >= 0.989
    assert len(meta["featured_timestamps"]) >= 5


def test_docs_openapi_available() -> None:
    resp_docs = client.get("/docs")
    assert resp_docs.status_code == 200
    resp_schema = client.get("/openapi.json")
    assert resp_schema.status_code == 200
    schema = resp_schema.json()
    assert "/api/v1/fleet" in schema["paths"]
    assert "/api/v1/optimize/shift" in schema["paths"]


def test_fleet_100_machines_and_latency() -> None:
    ts = "2015-11-26 18:00:00"
    resp = client.get(f"/api/v1/fleet?timestamp={ts}&threshold=0.989")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_machines"] == 100
    assert data["red_count"] == 8
    assert data["red_count"] + data["amber_count"] + data["green_count"] == 100
    assert data["latency_ms"] < 250.0

    for m in data["machines"]:
        if m["prob_failure_48h"] >= 0.989:
            assert m["status"] == "ROJO"
        elif m["prob_failure_48h"] >= 0.50:
            assert m["status"] == "AMBAR"
        else:
            assert m["status"] == "VERDE"


def test_machine_detail_shap_and_forecast() -> None:
    ts = "2015-11-26 18:00:00"
    fleet = client.get(f"/api/v1/fleet?timestamp={ts}").json()
    top_machine_id = fleet["machines"][0]["machine_id"]

    resp = client.get(f"/api/v1/machines/{top_machine_id}?timestamp={ts}&history_hours=72")
    assert resp.status_code == 200
    detail = resp.json()
    assert detail["status"] == "ROJO"

    shap_info = detail["shap"]
    assert len(shap_info["top_factors"]) == 10
    assert any(abs(f["shap_value"]) > 0.0 for f in shap_info["top_factors"])
    for f in shap_info["top_factors"]:
        assert math.isfinite(f["shap_value"])
        assert f["label_es"]
        assert f["direction"] in ("Aumenta riesgo", "Reduce riesgo")

    shap_comp = detail["shap_component"]
    assert shap_comp["target_component"] == detail["top_component"]
    assert len(shap_comp["top_factors"]) == 10
    assert any(abs(f["shap_value"]) > 0.0 for f in shap_comp["top_factors"])
    for f in shap_comp["top_factors"]:
        assert math.isfinite(f["shap_value"])
        assert f["label_es"]

    sensors = detail["telemetry"]["sensors"]
    assert set(sensors.keys()) == {"volt", "rotate", "pressure", "vibration"}
    for s_obj in sensors.values():
        assert len(s_obj["forecast_p50"]) == 24
        for p10, p50, p90 in zip(
            s_obj["forecast_p10"], s_obj["forecast_p50"], s_obj["forecast_p90"]
        ):
            assert p10 <= p50 <= p90


def test_counterfactual_reduces_risk() -> None:
    ts = "2015-11-26 18:00:00"
    fleet = client.get(f"/api/v1/fleet?timestamp={ts}").json()
    red_machine = fleet["machines"][0]
    mid = red_machine["machine_id"]
    comp = red_machine["top_component"]

    resp = client.post(
        f"/api/v1/machines/{mid}/counterfactual",
        json={
            "timestamp": ts,
            "replace_comps": [comp],
            "clear_errors": True,
            "sensor_deltas": {},
            "threshold": 0.989,
        },
    )
    assert resp.status_code == 200
    cf = resp.json()
    assert cf["prob_after"] < cf["prob_before"]
    assert cf["risk_reduction_pct"] > 50.0
    assert cf["auto_recommendation"]["prob_after"] < cf["prob_before"]
    assert "Sustituir" in cf["auto_recommendation"]["summary_es"]


def test_pulp_shift_solver_capacity_and_optimality() -> None:
    ts = "2015-11-26 18:00:00"
    resp = client.post(
        "/api/v1/optimize/shift",
        json={
            "timestamp": ts,
            "max_technicians": 3,
            "cost_fn": 20.0,
            "cost_fp": 1.0,
            "threshold": 0.989,
        },
    )
    assert resp.status_code == 200
    opt = resp.json()
    assert opt["solver_status"] == "Optimal"
    assert opt["selected_count"] == 3
    assert opt["deferred_count"] >= 5
    assert opt["expected_cost_optimal"] < opt["expected_cost_no_action"]
    assert opt["expected_cost_saved"] > 0.0
    ranks = [o["priority_rank"] for o in opt["selected_orders"]]
    assert ranks == [1, 2, 3]


def test_economic_policy_replicates_andoni_4_4() -> None:
    resp = client.get("/api/v1/economic/policy?cost_fn=20&cost_fp=1&threshold=0.989")
    assert resp.status_code == 200
    pol = resp.json()
    assert pol["calibrated_policy"]["relative_cost"] == 33.0
    assert pol["baseline_050_policy"]["relative_cost"] == 406.0
    assert abs(pol["cost_reduction_vs_050_pct"] - 91.87) < 0.05


def test_predict_raw_and_error_handling() -> None:
    resp_ok = client.post(
        "/api/v1/predict",
        json={
            "features": {
                "volt": 170.5,
                "rotate": 445.0,
                "pressure": 102.0,
                "vibration": 41.0,
                "age": 12.0,
                "hours_since_maint_comp2": 950.0,
                "model_model3": 1.0,
            },
            "threshold": 0.989,
        },
    )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert 0.0 <= body["prob_failure_48h"] <= 1.0
    assert body["top_component"] in ("comp1", "comp2", "comp3", "comp4")

    assert client.get("/api/v1/machines/999").status_code == 404
    assert client.get("/api/v1/fleet?timestamp=2099-01-01%2000:00:00").status_code == 404


def test_frontend_routes_available() -> None:
    resp_root = client.get("/")
    assert resp_root.status_code == 200
    assert "Mantenimiento Predictivo" in resp_root.text
    assert "/static/app.js" in resp_root.text

    resp_css = client.get("/static/styles.css")
    assert resp_css.status_code == 200
    assert ".fleet-grid" in resp_css.text

    resp_js = client.get("/static/app.js")
    assert resp_js.status_code == 200
    assert "/api/v1/fleet" in resp_js.text

