# Estimación de Peso Unitario ($\gamma$) desde CPT y Propagación Vertical de Incertidumbre

https://notebook.google.com/notebook/2b61ae99-9196-41bc-9009-eca7640215f7

Repositorio de código y análisis reproducible para el estudio comparativo entre **correlaciones empíricas tradicionales** y **modelos de *machine learning*** en la estimación del peso unitario total del suelo ($\gamma$) a partir de ensayos de penetración de cono (CPT/CPTu), evaluando cómo el **sesgo sistemático (`MBE`)** y la **dispersión aleatoria** se propagan al integrarse verticalmente en variables de diseño geotécnico ($\sigma'_{v0}$, $I_c$ y $LPI$).

> **Enfoque científico:** Más allá de optimizar el error puntual de $\gamma$, el objetivo central es cuantificar **cómo cambia la estructura del error** (sesgo frente a ruido aleatorio) al acumularse en profundidad sobre miles de perfiles reales *in situ*.

---

## 1. Estructura de Datos

Los datos provienen de la colección geotécnica de **Premstaller Geotechnik / TU Graz** (cuencas sedimentarias, glaciares y lacustres de Europa Central). Se utilizan dos conjuntos de datos complementarios que comparten exactamente los mismos nombres de señales CPT:

| Dataset | Rol en el estudio | Volumen | Sondajes únicos | Disponibilidad de $\gamma$ |
| :--- | :--- | :--- | :--- | :--- |
| **`Dataset 2`** (`Dataset2_Coupled_Geotechnical_CPT.parquet`) | Entrenamiento, validación cruzada (`GroupKFold`), ablación de `u2` y diagnóstico de sesgo | 1,544 filas (**1,182 válidas** con $\gamma$) | 148 (`CPT_name`) | Sí (`gamma (kN/m3)`) |
| **`Dataset 1`** (Perfiles continuos CPT/CPTu/SCPT/SCPTu) | Inferencia masiva y propagación vertical de errores ($\sigma'_{v0}$, $I_c$, $LPI$) | 15,396,387 filas | 11,684 (`ID`) | No (variable a estimar) |

* **Cobertura instrumental de `Dataset 1`:** Todos los perfiles pertenecen a la familia de penetración de cono y se conservan: **8,468 sondajes con piezocono** (`CPTu` + `SCPTu`, 72.5% de los perfiles, `u2` > 99.4% válido) y **3,216 sin piezocono** (`CPT` + `SCPT`, 27.5% de los perfiles, `u2` = 0% por diseño del equipo).
* **Dominio estratigráfico y profundidad:** Predominan arenas (`SBT 6` ~49%, `SBT 5` ~18%) y suelos finos (`SBT 3` ~14%, `SBT 4` ~13%). La mediana de profundidad máxima es de **15.1 m** con picos en 10 y 20 m; debido al sesgo de término de campaña más allá de los 20 m, la propagación del índice de potencial de licuación ($LPI$) se acota al horizonte estándar de **0–20 m**.
* **Control espacial en `Dataset 2`:** Incluye `Horizontal distance (m)` (separación en planta entre la perforación de laboratorio y el ensayo CPT), `Destination (-)` (4 subcuencas/proyectos) y propiedades índice auxiliares (`gamma_d`, `water_content`, `e0`, `OCR`) usadas únicamente para diagnóstico de residuos.

---

## 2. Arquitectura del Pipeline (Notebooks)

El proyecto se organiza en notebooks secuenciales y desacoplados para mantener el código limpio, ahorrar memoria RAM y evitar fuga de datos (*data leakage*):

| Etapa | Notebook | Responsabilidad | Salida principal |
| :--- | :--- | :--- | :--- |
| **1. EDA** | `001a_EDA_DS1.ipynb`<br>`001b_EDA_DS2.ipynb` | Auditoría separada de nulos, geometría vertical ($\Delta z$), anomalías físicas y cruce de dominios 1D/2D (`Rf` vs. `log10(qc)`). | Figuras exploratorias, reglas de limpieza y `ds1_sample_eda.parquet` (100k filas). |
| **2. Limpieza (ETL)** | `002_ETL_Limpieza.ipynb` | Aplicación de filtros físicos consistentes (`qc > 0`, `fs > 0`, `Depth >= 0`, exclusión de `SBT == 0`) y optimización de tipos (`float32` en `Dataset 1`). **Conserva `Horizontal distance (m)`** sin recortarla irreversiblemente. | `data/interim/ds1_clean.parquet`<br>`data/interim/ds2_clean.parquet` |
| **3. Feature Engineering** | `003_Feature_Engineering.ipynb` | Fórmulas deterministas fila a fila compartidas entre ambos datasets: `qt`, `Rf`, logaritmos (`log10`) y estimaciones empíricas base. **Sin usar $Q_{tn}$ ni $F_r$** para evitar circularidad física con $\gamma$. | `data/processed/ds1_features.parquet`<br>`data/processed/ds2_features.parquet` |
| **4. Modelamiento ML** | `004_Modelamiento_ML.ipynb` | Benchmark con `GroupKFold` (`CPT_name`), sensibilidad por distancia horizontal, ablación de `u2` por `SBT`, intervalos de incertidumbre y exportación del modelo ganador. | Modelo entrenado (`.joblib`), métricas OOF y tabla de ablación. |
| **5. Propagación** | `005_Propagacion_DS1.ipynb` | Inferencia vectorizada sobre los 15.4M de filas de `Dataset 1` e integración vertical del error e incertidumbre en $\sigma'_{v0}$, $I_c$ y $LPI$ (0–20 m). | Métricas de propagación por perfil/`SBT` y figuras finales del artículo. |

---

## 3. Modelos y Metodología de Evaluación

Para mantener el estudio acotado, riguroso y sin *scope creep*, se comparan dos familias de estimadores usando exactamente las mismas particiones de validación:

### 3.1 Referencias empíricas (*Baselines*)
* **Robertson & Cabal (2010) [Referencia principal]:**
  $$\frac{\gamma}{\gamma_w} = 0.27 \log_{10}(R_f) + 0.36 \log_{10}\left(\frac{q_t}{p_a}\right) + 1.236$$
  Donde $\gamma_w = 9.81\text{ kN/m}^3$ y $p_a = 0.1\text{ MPa}$. En perfiles `CPTu`/`SCPTu` se utiliza $q_t = q_c + u_2(1 - a)$; en perfiles `CPT`/`SCPT` sin sensor piezométrico se asume $q_t = q_c$.
* **Correlaciones opcionales de contraste:** Si se amplía la comparativa empírica, se priorizan formulaciones que utilicen las mismas columnas CPT ya disponibles (como **Mayne, 2014** o **Lengkeek et al., 2018**).

### 3.2 Modelos de *Machine Learning*
Todos los pasos que aprenden parámetros de los datos (imputación o escalado) se encapsulan dentro de un `Pipeline` por *fold*:
* **Ridge Regression (Log-Linear):** Modelo lineal regularizado de referencia para cuantificar cuánto explica una relación suave en espacio logarítmico.
* **Random Forest Regressor:** Ensamble de *bagging* robusto frente a ruido de emparejamiento.
* **LightGBM / XGBoost:** Modelos de *gradient boosting* de árboles; además de estimación puntual, permiten obtener **intervalos de predicción cuantílicos** ($P_5, P_{50}, P_{95}$) para comparar la incertidumbre de cada metodología.

### 3.3 Estrategia de variables y estudio de ablación de `u2`
Dado que `Dataset 2` tiene 100% de disponibilidad en `u2 (MPa)` pero `Dataset 1` carece de él en el 27.5% de los sondajes (`CPT` + `SCPT`), se define una arquitectura de dos niveles:

1. **Modelo A (Universal — Principal):** Entrenado exclusivamente con señales presentes en el 100% de los sondajes: `Depth (m)`, `qc (MPa)`, `fs (MPa)`, `Rf (%)` y sus transformaciones logarítmicas (`log10_qt`, `log10_fs`, `log10_rf`, `log10_z`).
2. **Modelo B (Ablación con piezocono):** Exactamente el mismo modelo y los mismos *folds*, añadiendo únicamente `u2 (MPa)` en escala lineal (puede ser $\le 0$). El contraste $\Delta\text{RMSE} = \text{RMSE}_B - \text{RMSE}_A$ y el cambio en sesgo (`MBE`) se desglosan por categoría **`SBT`** para cuantificar si la presión de poros aporta valor real en arcillas/limos (`SBT 3–4`) frente a arenas drenadas (`SBT 5–6`).

### 3.4 Validación y métricas
* **Validación espacial sin fuga:** `GroupKFold(n_splits=5)` agrupando por **`CPT_name`** (148 sondajes) para evitar que muestras vecinas de un mismo perfil queden simultáneamente en entrenamiento y validación. Adicionalmente, puede ejecutarse `LeaveOneGroupOut` sobre `Destination (-)` (4 subcuencas) para evaluar transferibilidad regional.
* **Sensibilidad a ruido espacial:** Evaluación en `004` comparando subconjuntos por `Horizontal distance (m)` ($\le 2\text{ m}$, $\le 5\text{ m}$, $\le 10\text{ m}$ y sin filtro).
* **Métricas clave:**
  * **RMSE** ($\text{kN/m}^3$): Error cuadrático medio global y por `SBT`.
  * **MAE** ($\text{kN/m}^3$) y **P90 AE**: Error absoluto medio y percentil 90 de error absoluto.
  * **MBE (Sesgo medio):** $\overline{\hat{\gamma} - \gamma_{\text{lab}}}$. Métrica crítica porque el sesgo sistemático se acumula linealmente al integrar $\sigma_{v0}(z) = \int \gamma(z)\,dz$, mientras que el ruido aleatorio centrado tiende a cancelarse.
  * **$R^2$:** Coeficiente de determinación.

---

## 4. Estructura de Carpetas Recomendada

```text
proyecto-cpt-gamma/
├── data/
│   ├── raw/            # Archivos originales (solo lectura)
│   ├── interim/        # Salidas limpias de 002 y muestra EDA de DS1
│   └── processed/      # Features finales de 003 listas para modelar/inferir
├── notebooks/
│   ├── 001a_EDA_DS1.ipynb
│   ├── 001b_EDA_DS2.ipynb
│   ├── 002_ETL_Limpieza.ipynb
│   ├── 003_Feature_Engineering.ipynb
│   ├── 004_Modelamiento_ML.ipynb
│   └── 005_Propagacion_DS1.ipynb
├── src/                # Funciones compartidas (ej. features.py, metrics.py)
├── results/            # Tablas CSV, predicciones OOF y modelos (.joblib)
├── figures/            # Gráficos finales para el manuscrito
├── README.md
└── requirements.txt
```

---

## 5. Requisitos e Instalación

```bash
python -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install numpy pandas pyarrow scikit-learn lightgbm xgboost matplotlib seaborn jupyter
```

---

## 6. Próximos Hitos
- [ ] Completar `001b_EDA_DS2.ipynb` (sensibilidad por `Horizontal distance (m)`, coherencia $\gamma \approx \gamma_d(1+w/100)$ y traslape 2D contra `ds1_sample_eda.parquet`).
- [ ] Ejecutar `002_ETL_Limpieza.ipynb` y `003_Feature_Engineering.ipynb` con reglas validadas.
- [ ] Correr el benchmark base, intervalos cuantílicos y ablación de `u2` por `SBT` en `004_Modelamiento_ML.ipynb`.
- [ ] Ejecutar propagación vertical en $\sigma'_{v0}$, $I_c$ y $LPI$ (0–20 m) sobre `Dataset 1` en `005_Propagacion_DS1.ipynb`.