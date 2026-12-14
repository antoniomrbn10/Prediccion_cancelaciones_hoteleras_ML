# 🏨 Predicción de cancelación de reservas hoteleras

Caso práctico de Machine Learning · Máster en Data Science & IA (Evolve Academy)

Modelo de clasificación que estima, **en el momento de la reserva**, la probabilidad de que esa reserva se cancele. El objetivo es dar al equipo de Revenue Management una herramienta para activar acciones preventivas: upgrades con descuento, depósito no reembolsable selectivo o ajuste de la política de overbooking.

## Contexto de negocio

Una cadena hotelera con dos propiedades en Portugal sufre un ~37% de cancelaciones. Hay dos errores posibles y ambos cuestan dinero:

- **Cancelación no detectada** → habitación vacía a precio de coste.
- **Acción preventiva innecesaria** → molestamos (o gastamos una acción de retención) en un cliente que nunca iba a cancelar.

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `solucion_cancelacion_hotelera.ipynb` | Notebook completo y ejecutado: EDA, limpieza, feature engineering, modelado, optimización, interpretabilidad y conclusiones |
| `reservas_hoteleras.csv` | Dataset (~119.000 reservas, 2015-2017) |
| `presentacion_cancelaciones_hoteleras.pptx` | Presentación orientada a negocio (Revenue Manager) |
| `README.md` | Este documento |

## Dataset

*Hotel Booking Demand* — Antonio, Almeida & Nunes (2019). *Data in Brief, 22, 41–49.*
Disponible en Kaggle: `jessemostipak/hotel-booking-demand` (licencia CC0).

- 119.390 reservas · 2 hoteles (City Hotel y Resort Hotel) · julio 2015 – agosto 2017
- Variable objetivo: `is_canceled` (1 = cancelada)

## Metodología

1. **EDA técnico** — nulos, duplicados, variables constantes y outliers, razonando cada decisión caso a caso.
2. **Data leakage** — se excluyen `reservation_status`, `reservation_status_date` y `assigned_room_type`, porque revelan (o se conocen después de) el resultado de la reserva.
3. **EDA de negocio** — cancelación por hotel, canal, mes, antelación, ADR, tipo de depósito y país, con una conclusión accionable por gráfico.
4. **Tratamiento de nulos** — se tratan como información (`Sin_agencia`, `Unknown`, `has_company`) en lugar de borrarse.
5. **Feature engineering** — `total_guests`, `total_nights`, `is_family`, `adr_per_person`, `has_previous_cancellations`, `is_high_season`, `is_direct_booking`, `no_deposit_flag`, cada una con justificación de negocio.
6. **Partición temporal** — train (70%) / validación (15%) / test (15%) ordenados por fecha de reserva (`arrival_date − lead_time`). Nunca se usa validación cruzada aleatoria, para no filtrar información del futuro al pasado.
7. **Modelado** — Regresión Logística (baseline), Random Forest, XGBoost y LightGBM; desbalanceo gestionado con `class_weight` / `scale_pos_weight`.
8. **Optimización** — Optuna (25 pruebas) sobre el AUC en el conjunto de validación temporal.
9. **Interpretabilidad** — SHAP (summary plot global y waterfall de una reserva de alto y otra de bajo riesgo).

### Decisiones de limpieza

| Caso | Decisión | Motivo |
|---|---|---|
| ADR negativo (1 fila) | Eliminar | Sin explicación de negocio; error de captura |
| ADR extremo, 5.400 € (1 fila) | Eliminar | Orden de magnitud por encima de lo plausible |
| Más de 10 adultos (12 filas) | Eliminar | No siguen un patrón de grupo/touroperador |
| 0 huéspedes (180 filas) | Eliminar | Una estancia sin huéspedes no tiene sentido |

En total se eliminan 194 filas (0,16%).

## Resultados (conjunto de test, umbral 0,5)

| Modelo | AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| **LightGBM (Optuna, train+val)** | **0,875** | 0,649 | 0,709 | 0,599 |
| XGBoost | 0,870 | 0,632 | 0,703 | 0,574 |
| LightGBM (sin ajustar) | 0,869 | 0,630 | 0,699 | 0,573 |
| Random Forest | 0,832 | 0,559 | 0,718 | 0,457 |
| Regresión Logística (baseline) | 0,828 | 0,595 | 0,616 | 0,576 |

Un AUC en torno a 0,83–0,88 es el rango esperable para este problema; un valor cercano a 0,99 habría indicado fuga de información.

**Enfoque por umbral de negocio:** actuando sobre el 20% de reservas con mayor riesgo (umbral ≈ 0,65), la precisión es del 73,6% y se detecta el 49,6% de las cancelaciones reales.

## Hallazgos principales

- **Antelación:** la cancelación crece de forma casi monótona con el `lead_time` (11% a 0-7 días → 68% a más de un año).
- **Depósito "no reembolsable":** presenta ~99% de cancelación, no menos. Su diseño y su segmento de aplicación deberían revisarse con negocio.
- **Canal:** las reservas por agencia/touroperador (TA/TO) cancelan ~41% frente a ~17% de la reserva directa.
- **País:** el mercado doméstico (Portugal) cancela ~57%, muy por encima del resto.
- **Variables más importantes del modelo:** antelación, tipo de depósito, canal de distribución y país de origen.

## Propuesta de negocio

- **Riesgo alto (top 20%)** → acción dirigida y cara (upgrade con descuento, contacto proactivo).
- **Riesgo medio** → acción barata y masiva (recordatorio automático, flexibilidad de fechas).
- **Riesgo bajo** → sin acción, para no generar fricción innecesaria.

Los costes de habitación vacía y de cada acción son hipotéticos; el siguiente paso es validarlos con Revenue Management.

## Cómo ejecutarlo

Requisitos: Python 3.11 o 3.12 (con 3.14 pueden faltar ruedas compiladas para varias librerías).

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install pandas numpy matplotlib seaborn scikit-learn \
    xgboost lightgbm optuna shap ipykernel jupyter
```

Coloca `reservas_hoteleras.csv` en la misma carpeta que el notebook, selecciona el kernel de `.venv312` y ejecuta todas las celdas de arriba abajo.

**Notas para macOS:**
- XGBoost necesita OpenMP: `brew install libomp`.
- Evita guardar el proyecto en carpetas sincronizadas con iCloud Drive: puede provocar errores de lectura del CSV (`Errno 89`).

## Próximos pasos

- Validar con negocio los costes reales de una habitación vacía y de cada acción preventiva para fijar el umbral óptimo.
- Revisar la política de depósito no reembolsable.
- Reentrenar periódicamente con las reservas más recientes.
- Explorar datos adicionales (precios de la competencia, eventos locales, clima).

## Referencia

Antonio, N., Almeida, A. & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49.
