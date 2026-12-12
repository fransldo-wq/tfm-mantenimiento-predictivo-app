"""FastAPI REST service & OpenAPI (/docs) for the Section 4.5 prototype."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.engine import PredictiveMaintenanceEngine, get_engine


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


class CounterfactualRequest(BaseModel):
    timestamp: str | None = Field(
        default=None, description="Marca temporal ISO (ej. '2015-11-26 18:00:00')."
    )
    replace_comps: list[str] = Field(
        default_factory=list,
        description="Lista de componentes a sustituir ('comp1' a 'comp4').",
    )
    clear_errors: bool = Field(
        default=False,
        description="Reiniciar a 0 las alarmas recientes de las últimas 24 h.",
    )
    sensor_deltas: dict[str, float] = Field(
        default_factory=dict,
        description="Ajustes deseados en sensores ('volt', 'rotate', 'pressure', 'vibration').",
    )
    threshold: float = Field(default=0.989, ge=0.0, le=1.0)
    amber_threshold: float = Field(default=0.50, ge=0.0, le=1.0)


class ShiftOptimizeRequest(BaseModel):
    timestamp: str | None = Field(
        default=None, description="Marca temporal del turno a planificar."
    )
    max_technicians: int = Field(
        default=3, ge=0, le=100, description="Capacidad máxima de intervenciones en el turno (K)."
    )
    cost_fn: float = Field(
        default=20.0, gt=0.0, description="Coste relativo de un fallo no anticipado (C_FN)."
    )
    cost_fp: float = Field(
        default=1.0, gt=0.0, description="Coste relativo de una intervención preventiva (C_FP)."
    )
    threshold: float = Field(default=0.989, ge=0.0, le=1.0)
    amber_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    min_prob_candidate: float = Field(default=0.15, ge=0.0, le=1.0)


class RawPredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Diccionario con las 55 variables del Apartado 4.2 (mínimo sensores base).",
    )
    threshold: float = Field(default=0.989, ge=0.0, le=1.0)
    amber_threshold: float = Field(default=0.50, ge=0.0, le=1.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="API de Mantenimiento Predictivo Inteligente — TFM UNIR",
    description=(
        "Servicio REST de inferencia horaria (Gradient Boosting 4.3), calibración económica "
        "(τ*=0,989, Apartado 4.4), explicabilidad local (SHAP TreeExplainer), análisis "
        "contrafáctico What-If y optimización de órdenes de turno con PuLP MILP."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_frontend_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _engine() -> PredictiveMaintenanceEngine:
    return get_engine()


@app.get("/", include_in_schema=False)
def root():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            str(index_file),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
        )
    return JSONResponse(
        {
            "service": "API de Mantenimiento Predictivo Inteligente — TFM UNIR",
            "status": "ok",
            "docs": "/docs",
            "health": "/api/v1/health",
        }
    )


@app.get("/api/v1/health", summary="Estado del servicio y modelos cargados")
def health() -> dict[str, Any]:
    eng = _engine()
    return {
        "status": "ok",
        "models_loaded": True,
        "feature_count": len(eng.feature_names),
        "test_rows": len(eng.fleet_df),
        "default_timestamp": eng.default_timestamp,
        "default_threshold": eng.default_threshold,
    }


@app.get("/api/v1/metadata", summary="Métricas validadas (4.3/4.4) y timestamps destacados")
def metadata() -> dict[str, Any]:
    eng = _engine()
    return {
        **eng.metadata,
        "default_timestamp": eng.default_timestamp,
        "available_timestamps_count": len(eng.available_timestamps),
        "sample_timestamps": eng.available_timestamps[::6],
    }


@app.get("/api/v1/fleet", summary="Semáforo de estado de las 100 máquinas")
def fleet_status(
    timestamp: str | None = Query(default=None, description="Fecha y hora (YYYY-MM-DD HH:MM:SS)"),
    threshold: float = Query(default=0.989, ge=0.0, le=1.0),
    amber_threshold: float = Query(default=0.50, ge=0.0, le=1.0),
) -> dict[str, Any]:
    try:
        return _engine().get_fleet_status(
            timestamp=timestamp, threshold=threshold, amber_threshold=amber_threshold
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/machines/{machine_id}", summary="Detalle, sensores 72h/24h y SHAP local")
def machine_detail(
    machine_id: int,
    timestamp: str | None = Query(default=None),
    threshold: float = Query(default=0.989, ge=0.0, le=1.0),
    amber_threshold: float = Query(default=0.50, ge=0.0, le=1.0),
    history_hours: int = Query(default=72, ge=12, le=168),
) -> dict[str, Any]:
    try:
        return _engine().get_machine_detail(
            machine_id=machine_id,
            timestamp=timestamp,
            threshold=threshold,
            amber_threshold=amber_threshold,
            history_hours=history_hours,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post(
    "/api/v1/machines/{machine_id}/counterfactual",
    summary="Simulador contrafáctico What-If de intervención en taller",
)
def counterfactual(machine_id: int, payload: CounterfactualRequest) -> dict[str, Any]:
    try:
        return _engine().simulate_counterfactual(
            machine_id=machine_id,
            timestamp=payload.timestamp,
            replace_comps=payload.replace_comps,
            clear_errors=payload.clear_errors,
            sensor_deltas=payload.sensor_deltas,
            threshold=payload.threshold,
            amber_threshold=payload.amber_threshold,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/api/v1/optimize/shift",
    summary="Planificador óptimo de órdenes de turno con Solver PuLP (MILP)",
)
def optimize_shift(payload: ShiftOptimizeRequest) -> dict[str, Any]:
    try:
        return _engine().optimize_shift_schedule(
            timestamp=payload.timestamp,
            max_technicians=payload.max_technicians,
            cost_fn=payload.cost_fn,
            cost_fp=payload.cost_fp,
            threshold=payload.threshold,
            amber_threshold=payload.amber_threshold,
            min_prob_candidate=payload.min_prob_candidate,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get(
    "/api/v1/economic/policy",
    summary="Evaluación por eventos 48 h (Apartado 4.4) comparando τ* vs 0,50",
)
def economic_policy(
    cost_fn: float = Query(default=20.0, gt=0.0),
    cost_fp: float = Query(default=1.0, gt=0.0),
    threshold: float = Query(default=0.989, ge=0.0, le=1.0),
) -> dict[str, Any]:
    try:
        return _engine().evaluate_economic_policy(
            cost_fn=cost_fn, cost_fp=cost_fp, threshold=threshold
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/api/v1/predict",
    summary="Inferencia directa desde sistemas externos ERP/CMMS (55 variables)",
)
def predict_raw(payload: RawPredictRequest) -> dict[str, Any]:
    try:
        return _engine().predict_raw(
            features=payload.features,
            threshold=payload.threshold,
            amber_threshold=payload.amber_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
