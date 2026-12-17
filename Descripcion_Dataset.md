# Descripción de Datasets — Estimación de Peso Unitario ($\gamma$) y Propagación de Errores en CPT

Documentación técnica de los dos conjuntos de datos geotécnicos (colección **Premstaller Geotechnik / TU Graz**, Europa Central) utilizados para comparar correlaciones empíricas tradicionales (como **Robertson & Cabal, 2010**) frente a modelos de *machine learning* en la estimación del peso unitario total del suelo ($\gamma$) y evaluar la propagación vertical del error en variables derivadas ($\sigma'_{v0}$, $I_c$ y $LPI$).

> **Cita / fuente oficial:** *10.1016/j.dib.2026.113428*

---

## 1. Resumen comparativo

| Característica | Dataset 1 (Perfiles continuos *in situ*) | Dataset 2 (`Dataset2_Coupled_Geotechnical_CPT.parquet`) |
| :--- | :--- | :--- |
| **Rol en el estudio** | Inferencia masiva y propagación vertical de errores ($\sigma'_{v0}$, $I_c$, $LPI$) | Entrenamiento, validación cruzada (`GroupKFold`) y diagnóstico de sesgo vs. dispersión |
| **Filas totales** | 15,396,387 | 1,544 |
| **Columnas** | 12 | 34 |
| **Sondajes únicos** | 11,684 (`ID`) | 148 (`CPT_name`, sobre las 1,544 filas totales) |
| **Tipos de ensayo** | `CPT`, `CPTu`, `SCPT`, `SCPTu` | Ensayos con piezocono (`u2` completo al 100%) |
| **Variable objetivo ($\gamma$)** | No disponible (variable a estimar) | Sí: `gamma (kN/m3)` en **1,182 registros válidos** (76.55%) |
| **Naturaleza del dato** | Registros continuos de penetración de cono | Pares discretos: muestra de laboratorio acoplada al CPT más cercano en profundidad |

---

## 2. Dataset 1 — Perfiles continuos CPT/CPTu/SCPT/SCPTu

Conjunto de datos de campo empleado en la etapa de inferencia para evaluar cómo el sesgo sistemático (`MBE`) y la dispersión aleatoria del error en $\gamma$ se comportan al integrarse verticalmente a lo largo de perfiles reales.

### 2.1 Auditoría de columnas y valores faltantes

| Columna | Tipo (`dtype`) | Válidos | Nulos | % Nulos | Descripción / Rol |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Dataset` | `object` | 15,396,387 | 0 | 0.00% | Etiqueta del subconjunto de origen |
| `ID` | `object` | 15,396,387 | 0 | 0.00% | Identificador único del sondaje (11,684 perfiles) |
| `database` | `object` | 15,396,387 | 0 | 0.00% | Base de datos de procedencia |
| `country` | `object` | 15,374,957 | 21,430 | 0.14% | País del ensayo |
| `Depth (m)` | `float64` | 15,393,560 | 2,827 | 0.02% | Profundidad de lectura (m) — *predictor base* |
| `test type` | `object` | 15,396,387 | 0 | 0.00% | Modalidad del ensayo de penetración |
| `qc (MPa)` | `float64` | 15,394,982 | 1,405 | 0.01% | Resistencia de punta (MPa) — *predictor base* |
| `fs (MPa)` | `float64` | 15,376,083 | 20,304 | 0.13% | Fricción lateral del manguito (MPa) — *predictor base* |
| `Rf (%)` | `float64` | 15,354,591 | 41,796 | 0.27% | Razón de fricción (%) — *predictor base* |
| `u2 (MPa)` | `float64` | 10,473,155 | 4,923,232 | 31.98% | Presión de poros en posición $u_2$ (MPa) — *ablación `CPTu`* |
| `Vs (m/s)` | `float64` | 26,722 | 15,369,665 | 99.83% | Velocidad de onda de corte (m/s) — *excluida* |
| `SBT` | `float64` | 15,392,764 | 3,623 | 0.02% | Tipo de comportamiento del suelo (*estratificación diagnóstica*) |

### 2.2 Distribución por tipo de ensayo (`test type`)

Todos los perfiles pertenecen a la familia de penetración de cono y se conservan para el análisis:

| `test type` | Lecturas | % Lecturas | Sondajes (`ID`) | % Sondajes | `u2 (MPa)` válidos | % `u2` disponible |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CPT` | 4,778,902 | 31.04% | 3,128 | 26.77% | 0 | 0.00% |
| `CPTu` | 9,832,045 | 63.86% | 7,895 | 67.57% | 9,816,139 | 99.84% |
| `SCPT` | 124,591 | 0.81% | 88 | 0.75% | 0 | 0.00% |
| `SCPTu` | 660,849 | 4.29% | 573 | 4.90% | 657,016 | 99.42% |
| **Total** | **15,396,387** | **100.00%** | **11,684** | **100.00%** | **10,473,155** | **68.02%** |

* **Con piezocono (`CPTu` + `SCPTu`):** 8,468 sondajes (72.48%) y 10,492,894 lecturas (68.15%), con disponibilidad de `u2` superior al 99.4%.
* **Sin piezocono (`CPT` + `SCPT`):** 3,216 sondajes (27.52%) y 4,903,493 lecturas (31.85%), sin sensor piezométrico por configuración instrumental (el resto de los nulos de `u2`, 19,739 filas, ocurre puntualmente dentro de `CPTu` y `SCPTu`).
* **Nota sobre $q_t$:** Este dataset no incluye $q_t$ precalculado; se deriva aplicando $q_t = q_c + u_2(1 - a)$ donde existe `u2` y asumiendo $q_t = q_c$ ($u_2 = 0$) en los perfiles sin piezocono.

### 2.3 Hallazgos preliminares del EDA visual

* **Profundidad máxima (`z_max`):** Mediana de **15.1 m**, con picos pronunciados en **10 m** y **20 m** correspondientes a profundidades estándar de término de campaña.
* **Composición estratigráfica (`SBT`):** Predominan los suelos granulares (`SBT 6`: ~49%; `SBT 5`: ~18%), seguidos por suelos finos (`SBT 3`: ~14%; `SBT 4`: ~13%). Las clases `SBT 0`, `1`, `2`, `8` y `9` representan fracciones marginales (`SBT 7` ≈ 2%).
* **Rango de $q_c$:** $\log_{10}(q_c\text{ [MPa]})$ abarca principalmente desde aproximadamente $-1$ ($0.1\text{ MPa}$) hasta $2$ ($100\text{ MPa}$), con moda en torno a $1.2\text{–}1.3$ ($16\text{–}20\text{ MPa}$).
* **Efecto de término de campaña a los 20 m:** En el perfil compuesto ponderado por sondaje, la mediana de $q_c$ asciende hasta ~16.5 MPa cerca de los 19 m y cae bruscamente a ~7–9 MPa entre 23 y 29 m (los sondajes más profundos corresponden en mayor proporción a depósitos blandos). Por este motivo, el cálculo de $LPI$ se acota al horizonte estándar de **0–20 m**.

---

## 3. Dataset 2 — Base acoplada laboratorio–CPT (`Dataset2_Coupled_Geotechnical_CPT.parquet`)

Base supervisada que empareja ensayos de laboratorio con lecturas CPT registradas a la misma profundidad (`Depth (m)`). De las **1,544 filas** totales, **362 carecen de medición de peso unitario (`gamma (kN/m3)`)**, dejando **1,182 registros válidos** para entrenamiento y validación.

### 3.1 Identificadores y control espacial

| Columna | Tipo (`dtype`) | Válidos | Nulos | % Nulos | Únicos | Uso metodológico |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `Destination (-)` | `string[python]` | 1,544 | 0 | 0.00% | 4 | Proyecto o subcuenca geográfica (pruebas de transferibilidad regional) |
| `Horizontal distance (m)` | `float64` | 1,543 | 1 | 0.06% | 156 | Distancia horizontal CPT–sondaje (análisis de sensibilidad espacial: p. ej. $\le 2, 5, 10\text{ m}$ y sin filtro) |
| `sampling_name (-)` | `string[python]` | 1,544 | 0 | 0.00% | 368 | Identificador de perforación/muestreo |
| `CPT_name` | `string[python]` | 1,544 | 0 | 0.00% | 148 | Grupo en `GroupKFold` para evitar fuga espacial entre profundidades de un mismo sondaje |

### 3.2 Señales CPT y variable objetivo

| Columna | Tipo (`dtype`) | Válidos | Nulos | % Nulos | Únicos | Rol en el estudio |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `Depth (m)` | `float64` | 1,544 | 0 | 0.00% | 843 | Predictor universal |
| `qc (MPa)` | `float64` | 1,544 | 0 | 0.00% | 1,084 | Predictor universal |
| `fs (MPa)` | `float64` | 1,544 | 0 | 0.00% | 1,040 | Predictor universal |
| `Rf (%)` | `float64` | 1,544 | 0 | 0.00% | 1,275 | Predictor universal |
| `u2 (MPa)` | `float64` | 1,544 | 0 | 0.00% | 1,112 | Ablación opcional (`CPTu`/`SCPTu`) |
| `SBT` | `int64` | 1,544 | 0 | 0.00% | 10 | Diagnóstico estratigráfico de errores |
| **`gamma (kN/m3)`** | `float64` | **1,182** | **362** | **23.45%** | **689** | **Variable objetivo ($y$)** |

### 3.3 Parámetros auxiliares de laboratorio (solo diagnóstico)

Estas 23 columnas **no se utilizan como variables predictoras ($X$)** porque no existen en `Dataset 1` y presentan alta proporción de nulos. Las propiedades índice más pobladas (`gamma_d`, `water_content`, `e0`, `OCR`) sirven únicamente para validar coherencia física y explicar el origen de los residuos en la discusión.

| Columna | Tipo (`dtype`) | Válidos | Nulos | % Nulos | Únicos |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `gamma_d (kN/m3)` | `float64` | 537 | 1,007 | 65.22% | 340 |
| `water_content (%)` | `float64` | 407 | 1,137 | 73.64% | 367 |
| `Eoed (MPa)` | `float64` | 328 | 1,216 | 78.76% | 247 |
| `su_CU_undisturbed (kPa)` | `float64` | 296 | 1,248 | 80.83% | 262 |
| `e0 (-)` | `float64` | 218 | 1,326 | 85.88% | 218 |
| `phi_CD (degree)` | `float64` | 213 | 1,331 | 86.20% | 59 |
| `cohesion_CD (kPa)` | `float64` | 213 | 1,331 | 86.20% | 68 |
| `OCR (-)` | `float64` | 210 | 1,334 | 86.40% | 176 |
| `su_DSS (kPa)` | `float64` | 165 | 1,379 | 89.31% | 136 |
| `E50_sigma3_eff (kPa)`* | `string[python]` | 42 | 1,502 | 97.28% | 39 |
| `E50 (MPa)`* | `string[python]` | 42 | 1,502 | 97.28% | 42 |
| `su_CUe_undisturbed (kPa)` | `float64` | 37 | 1,507 | 97.60% | 34 |
| `phi_SB (degree)` | `float64` | 32 | 1,512 | 97.93% | 9 |
| `cohesion_SB (kPa)` | `float64` | 32 | 1,512 | 97.93% | 14 |
| `su_FCT (kPa)` | `float64` | 32 | 1,512 | 97.93% | 19 |
| `E50ref (MPa)` | `float64` | 25 | 1,519 | 98.38% | 25 |
| `E50ref_m_parameter (-)` | `float64` | 25 | 1,519 | 98.38% | 3 |
| `su_UU_undisturbed (kPa)` | `float64` | 24 | 1,520 | 98.45% | 24 |
| `su_UU_remoulded (kPa)` | `float64` | 19 | 1,525 | 98.77% | 19 |
| `pocket_penetrometer (kPa)` | `float64` | 18 | 1,526 | 98.83% | 15 |
| `torvane (kPa)` | `float64` | 12 | 1,532 | 99.22% | 9 |
| `phi_RS_peak (degree)` | `float64` | 2 | 1,542 | 99.87% | 2 |
| `phi_RS_residual (degree)` | `float64` | 2 | 1,542 | 99.87% | 2 |

*\*Almacenadas como `string[python]` en el archivo crudo (requieren conversión/limpieza si se consultan numéricamente).*

---

## 4. Compatibilidad y reglas de diseño experimental

* **Esquema compartido:** Las columnas `Depth (m)`, `qc (MPa)`, `fs (MPa)`, `Rf (%)`, `u2 (MPa)` y `SBT` coinciden exactamente en nombre y unidad entre ambos archivos. En `Dataset 1`, `SBT` se tipa como `float64` por sus 3,623 nulos; en `Dataset 2` es `int64` sin nulos.
* **Núcleo predictor universal vs. ablación de `u2`:** Como el 100% de `Dataset 2` incluye `u2` pero el 31.98% de `Dataset 1` carece de él, el modelo principal se entrena exclusivamente con `Depth (m)`, `qc (MPa)`, `fs (MPa)`, `Rf (%)` y sus transformaciones logarítmicas (`log10`). El aporte de `u2` se evalúa aparte como ablación sobre el subconjunto `CPTu`/`SCPTu`.
* **Variables excluidas:** `Vs (m/s)` (99.83% de nulos en `Dataset 1`) y todos los ensayos de laboratorio no presentes en campo.
* **Sin circularidad física ni fuga de datos:** No se utilizan parámetros normalizados que dependan de $\sigma_{v0}$ o $\sigma'_{v0}$ (como $Q_{tn}$ o $F_r$) como entradas del modelo, porque su cálculo depende de $\gamma$. La validación se ejecuta mediante `GroupKFold` agrupando por `CPT_name`, y los filtros por `Horizontal distance (m)` se aplican dinámicamente en modelamiento sin recortar el archivo base de forma irreversible.

---

## 5. Flujo de notebooks recomendado

| Etapa | Notebook | Función |
| :--- | :--- | :--- |
| EDA | `001a_EDA_DS1.ipynb` / `001b_EDA_DS2.ipynb` | Auditoría separada (muestra liviana de DS1 para cruce 1D/2D en `001b`) |
| Limpieza | `002_ETL_Limpieza.ipynb` | Filtros físicos y tipado consistente para ambos datasets (`float32` en DS1) |
| Features | `003_Feature_Engineering.ipynb` | Cálculo determinista fila a fila compartido (`qt`, `Rf`, logaritmos, baseline empírico) |
| Modelado | `004_Modelamiento_ML.ipynb` | Benchmark con `GroupKFold`, sensibilidad espacial, intervalos de incertidumbre y exportación del modelo |
| Propagación | `005_Propagacion_DS1.ipynb` | Inferencia sobre `Dataset 1` e integración vertical en $\sigma'_{v0}$, $I_c$ y $LPI$ (0–20 m) |

---

## 6. Pendientes para cerrar antes de publicar

- [ ] Completar referencia bibliográfica/DOI oficial y licencia de uso de ambos datasets.
- [ ] Agregar ruta/nombre exacto del archivo `.parquet` de `Dataset 1` y distribución por `country` / `database`.
- [ ] Documentar paso vertical ($\Delta z$), continuidad y criterios exactos de filtrado físico (`qc`, `fs`, `Rf`, `gamma`, `SBT == 0`).
- [ ] Incorporar verificación de la definición de `Rf (%)` (`fs / qc` vs. `fs / qt`) y estadística descriptiva final de `Dataset 2` tras completar `001b_EDA_DS2.ipynb`.



