# Mantenimiento Predictivo Inteligente · Control de Flota Industrial (TFM UNIR)

Prototipo operativo del **Apartado 4.5** del Trabajo Fin de Máster del *Máster de Formación Permanente en Inteligencia Artificial en Procesos Industriales y Manufactura (ESIT – UNIR)*.

## Qué incluye esta aplicación

Arquitectura unificada **FastAPI + Interfaz Web Moderna (Tailwind CSS + Plotly.js)** empaquetada en un único contenedor Docker para **Google Cloud Run** (puerto dinámico `${PORT:-8080}`):

1. **Vista 1 — Estado de Flota (Semáforo 10×10):** monitorización horaria de 100 máquinas (horizonte 48 h), modos de sensibilidad (*Equilibrado* `τ* = 0,989` y *Máxima seguridad* `τ = 0,945` + ajuste avanzado/validación TFM), mapa clicable y tabla priorizada.
2. **Vista 2 — Diagnóstico de Máquina y Simulador:** probabilidad por componente (`comp1`–`comp4`), explicabilidad local **SHAP (`TreeExplainer`)** en lenguaje de planta, simulador contrafáctico de taller (*What-If* con recomendación mínima automática) y evolución de los 4 sensores (`72 h` + tendencia `12 h` + rango normal de planta + previsión `24 h` `P10–P90`).
3. **Vista 3 — Planificación de Turno y Ahorro:** optimizador de órdenes de trabajo bajo restricción de técnicos disponibles `K` (**PuLP MILP**) y validación económica acumulada de 73 días (Apartado 4.4: `-91,87 %` de coste frente al corte base `0,50`).
4. **Vista 4 — Integración API y Rendimiento (`/docs`):** documentación interactiva **OpenAPI / Swagger (`RNF-03`)**, prueba de velocidad en vivo para las 100 máquinas (`RNF-01 < 250 ms`) y probador directo `POST /api/v1/predict` para sistemas ERP/CMMS.

## Rutas principales

* `/` — Cuadro de mando industrial interactivo.
* `/docs` — Documentación interactiva **OpenAPI / Swagger**.
* `/api/v1/health` — Estado del servicio y modelos cargados.
* `/api/v1/fleet` — Evaluación simultánea de las 100 máquinas.
* `/api/v1/machines/{id}` — Diagnóstico detallado, SHAP local y series de sensores.
* `/api/v1/machines/{id}/counterfactual` — Simulador contrafáctico *What-If*.
* `/api/v1/optimize/shift` — Planificador óptimo de turno con solver PuLP MILP.
* `/api/v1/economic/policy` — Evaluación económica por eventos `48 h` (Apartado 4.4).
* `/api/v1/predict` — Inferencia directa en CPU para sistemas externos (ERP/CMMS).

## Despliegue continuo (Google Cloud Run) y ejecución local

El servicio está preparado para desplegarse directamente desde GitHub en **Google Cloud Run** mediante el [`Dockerfile`](Dockerfile) incluido (capa gratuita: `1 GiB` RAM, `1 vCPU`, puerto `8080`, mínimo `0` instancias).

Para ejecutarlo en local:

```bash
pip install -r requirements.txt
uvicorn backend.api:app --host 0.0.0.0 --port 8080
```

## Cifras validadas en memoria (tramo futuro oct–dic 2015, 174.300 registros)

* **Modelo binario (48 h, `HistGradientBoostingClassifier`):** `Precision = 0,7483`, `Recall = 0,9859`, `F2 = 0,9270`, `AUC-PR = 0,9706`.
* **Modelo multiclase (`comp1`–`comp4`):** `Precision Macro = 0,9865`, `Recall Macro = 0,9906`, `F2 Macro = 0,9897`, `AP Macro = 0,9987`.
* **Política económica por eventos 48 h (`20:1`, `τ* = 0,989`):** `148` intervenciones (`135` justificadas, `13` innecesarias), `135/136` averías reales detectadas (`99,26 %`), coste relativo **`33` frente a `406`** (`-91,87 %`).
