# Notebook experimental del TFM (Apartados 4.1–4.4)

Esta carpeta contiene el notebook unificado, ejecutado y validado en Google Colab, correspondiente al desarrollo experimental del Trabajo Fin de Máster. Incluye el código fuente, los resultados, las tablas y las figuras generadas durante las siguientes fases:

[Acceder al notebook experimental](./TFM_Mantenimiento_Predictivo_4_1_a_4_4.ipynb)

- **Apartado 4.1:** Análisis exploratorio (EDA) y diagnóstico de calidad del dato industrial.
- **Apartado 4.2:** Limpieza, alineación temporal e ingeniería de características (55 variables, horizonte 48 h).
- **Apartado 4.3:** Particionado temporal 80/20 con purga de 48 h, comparativa de modelos clásicos (*Gradient Boosting* ganador) y contraste con modelos fundacionales preentrenados de Hugging Face (`MOMENT`, `Chronos-Bolt`, `TimesFM 2.0`, `MOIRAI 1.1` — requiere GPU T4 en Colab para la Parte B).
- **Apartado 4.4:** Calibración económica del umbral de decisión por eventos (bloqueo 48 h, relación base 20:1 → `τ* = 0,989`) y análisis de sensibilidad.

> **Nota técnica:** Esta carpeta está excluida del contenedor Docker (`.dockerignore`) y no interfiere con el servicio web desplegado en Google Cloud Run.
