# Estimación de Peso Unitario ($\gamma$) desde CPT y Propagación Vertical de Incertidumbre

Repositorio de código y análisis reproducible para el estudio comparativo entre **correlaciones empíricas tradicionales** y **modelos de *machine learning*** en la estimación del peso unitario del suelo ($\gamma$) a partir de ensayos de penetración de cono (CPT/CPTu), evaluando cómo el **sesgo sistemático (`MBE`)** y la **dispersión aleatoria** se propagan al integrarse verticalmente en variables de diseño geotécnico ($\sigma'_{v0}$, $I_c$ y $LPI$).

> **Enfoque científico:** Más allá de optimizar el error puntual de $\gamma$, el objetivo central es cuantificar **cómo cambia la estructura del error** (sesgo frente a ruido aleatorio) al acumularse en profundidad sobre miles de perfiles reales *in situ*.

---

## 1. Estructura de Datos

Los datos provienen de la colección geotécnica de **Premstaller Geotechnik / TU Graz** (`Oberhollenzer et al., 2021`; cuencas sedimentarias, glaciares y lacustres de Europa Central). Se utilizan dos conjuntos de datos complementarios que comparten exactamente los mismos nombres de señales CPT:

| Dataset | Rol en el estudio | Volumen | Sondajes únicos | Disponibilidad de $\gamma$ |
| :--- | :--- | :--- | :--- | :--- |
| **`Dataset 2`** (`Dataset2_Coupled_Geotechnical_CPT.parquet`) | Entrenamiento, validación cruzada anidada (`Nested GroupKFold`), ablación de `u2` y diagnóstico de sesgo | 1,544 filas (**1,182 válidas** con $\gamma$) | 148 (`CPT_name`) | Sí (`gamma (kN/m3)`) |
| **`Dataset 1`** (Perfiles continuos CPT/CPTu/SCPT/SCPTu) | Inferencia masiva y propagación vertical de errores ($\sigma'_{v0}$, $I_c$, $LPI$) | 15,396,387 filas | 11,684 (`ID`) | No (variable a estimar) |

- **Cobertura instrumental de `Dataset 1`:** Todos los perfiles pertenecen a la familia de penetración de cono y se conservan: **8,468 sondajes con piezocono** (`CPTu` + `SCPTu`, 72.5% de los perfiles, `u2` > 99.4% válido) y **3,216 sin piezocono** (`CPT` + `SCPT`, 27.5% de los perfiles, `u2` = 0% por diseño del equipo).
- **Dominio estratigráfico y profundidad:** Predominan arenas (`SBT 6` ~49%, `SBT 5` ~18%) y suelos finos (`SBT 3` ~14%, `SBT 4` ~13%). La mediana de profundidad máxima es de **15.1 m** con picos en 10 y 20 m; debido al sesgo de término de campaña más allá de los 20 m, la propagación del índice de potencial de licuación ($LPI$) se acota al horizonte estándar de **0–20 m**.
- **Control espacial en `Dataset 2`:** Incluye `Horizontal distance (m)` (separación en planta entre la perforación de laboratorio y el ensayo CPT), `Destination (-)` (4 subcuencas/proyectos) y propiedades índice auxiliares (`gamma_d`, `water_content`, `e0`, `OCR`) usadas únicamente para diagnóstico de residuos.

---

## 2. Arquitectura del Pipeline (Notebooks)

El proyecto se organiza en notebooks secuenciales y desacoplados para mantener el código limpio, ahorrar memoria RAM y evitar fuga de datos (*data leakage*):

| Etapa | Notebook | Responsabilidad | Salida principal |
| :--- | :--- | :--- | :--- |
| **1. EDA** | `001a_EDA_DS1.ipynb`<br>`001b_EDA_DS2.ipynb` | Auditoría separada de nulos, geometría vertical ($\Delta z$), anomalías físicas, cruce de dominios 1D/2D (`Rf` vs. `log10(qc)`) y verificación de $\gamma$ total vs. $\gamma_{\text{sat}}$ (más presencia de suelos orgánicos/turbas ~10–12 kN/m³). | Figuras exploratorias, reglas de limpieza y `ds1_sample_eda.parquet` (100k filas). |
| **2. Limpieza (ETL)** | `002_ETL_Limpieza.ipynb` | Aplicación de filtros físicos consistentes (`qc > 0`, `fs > 0`, `Depth >= 0`, exclusión de `SBT == 0`) y optimización de tipos (`float32` en `Dataset 1`). **Conserva `Horizontal distance (m)`** sin recortarla irreversiblemente. | `data/interim/ds1_clean.parquet`<br>`data/interim/ds2_clean.parquet` |
| **3. Feature Engineering** | `003_Feature_Engineering.ipynb` | Fórmulas deterministas fila a fila compartidas entre ambos datasets: `qt`, `Rf`, logaritmos (`log10`, controlando `Depth == 0` si aplica) y estimaciones empíricas base. **Sin usar $Q_{tn}$ ni $F_r$** para evitar circularidad física con $\gamma$. | `data/processed/ds1_features.parquet`<br>`data/processed/ds2_features.parquet` |
| **4. Modelamiento ML** | `004_Modelamiento_ML.ipynb` | Benchmark con `Nested GroupKFold (5 × 4)` (`CPT_name`) + Optuna, sensibilidad por distancia horizontal, ablación de `u2` por `SBT`, intervalos de incertidumbre y exportación del modelo ganador. | Modelo entrenado (`.joblib`), métricas OOF y tabla de ablación. |
| **5. Propagación** | `005_Propagacion_DS1.ipynb` | Inferencia vectorizada sobre los 15.4M de filas de `Dataset 1` e integración vertical del error e incertidumbre en $\sigma'_{v0}$, $I_c$ y $LPI$ (0–20 m). | Métricas de propagación por perfil/`SBT` y figuras finales del artículo. |

---

## 3. Modelos y Metodología de Evaluación

Se formula la estimación de $\gamma$ estrictamente como un problema de **regresión continua supervisada**. Cualquier lectura por clase `SBT` o umbral de licuación ($LPI$) en `005` proviene de post-procesamiento geotécnico determinístico sobre $\hat{\gamma}$ continuo, no de clasificadores ML.

### 3.1 Referencias empíricas (*Baselines*)
- **Robertson & Cabal (2010) [Referencia principal]:**
  $$\frac{\gamma}{\gamma_w} = 0.27 \log_{10}(R_f) + 0.36 \log_{10}\left(\frac{q_t}{p_a}\right) + 1.236$$
  Donde $\gamma_w = 9.81\text{ kN/m}^3$ y $p_a = 0.1\text{ MPa}$. En perfiles `CPTu`/`SCPTu` se utiliza $q_t = q_c + u_2(1 - a)$; en perfiles `CPT`/`SCPT` sin sensor piezométrico se asume $q_t = q_c$.
- **Correlaciones opcionales de contraste:** Si `Dataset 2` presenta suelos orgánicos/turbas o se amplía la comparativa empírica, se priorizan formulaciones que utilicen las mismas columnas CPT ya disponibles, como **Lengkeek & Brinkgreve (2022)** (actualización orientada a arcillas blandas orgánicas y turbas; verificar ecuación y unidades de $q_t$ en kPa en la publicación original) o **Mayne (2014)**.

### 3.2 Modelos de *Machine Learning*
Todos los pasos que aprenden parámetros de los datos (imputación o `StandardScaler`) se encapsulan dentro de un `Pipeline` ajustado por *fold*:
- **Ridge Regression (Log-Linear):** Modelo lineal regularizado de referencia para cuantificar cuánto explica una relación suave en espacio logarítmico.
- **SVR (kernel RBF):** Regresión por vectores de soporte con superficie suave y continua en profundidad (físicamente deseable al integrar $\gamma(z)$). *Nota operativa:* `SVR.predict` en `scikit-learn` (`libsvm`, monohilo) tiene un costo alto sobre los 15.4M de filas de `Dataset 1`; solo se desplegará por bloques paralelizados si mejora claramente a los ensambles en `004`.
- **Random Forest Regressor (`RF_reg`):** Ensamble de *bagging* robusto frente a ruido de emparejamiento *(se usa la abreviatura `RF_reg` para evitar confusión con la razón de fricción `Rf (%)` del ensayo CPT)*.
- **LightGBM / XGBoost:** Modelos de *gradient boosting* de árboles; además de estimación puntual, `LightGBM` permite obtener **intervalos de predicción cuantílicos** ($P_5, P_{50}, P_{95}$) para comparar la incertidumbre frente a intervalos basados en residuos *out-of-fold* / *Conformal Prediction* en `Ridge` y `SVR`.



### 3.3 Estrategia de variables y estudio de ablación de `u2`
Dado que `Dataset 2` tiene 100% de disponibilidad en `u2 (MPa)` pero `Dataset 1` carece de él en el 27.5% de los sondajes (`CPT` + `SCPT`), se define una arquitectura de dos niveles libre de fuga instrumental:

1. **Modelo A (Universal — Principal):** Entrenado exclusivamente con señales independientes de `u2`, presentes en el 100% de los sondajes: `Depth (m)`, `qc (MPa)`, `fs (MPa)`, `Rf (%)` y sus transformaciones logarítmicas (**`log10_qc`**, `log10_fs`, `log10_rf`, `log10_z`). *No se incluye `log10_qt` en este nivel para evitar filtrar indirectamente `u2` desde `qt`.*
2. **Modelo B (Ablación con piezocono):** Exactamente el mismo modelo y los mismos *folds*, añadiendo únicamente `u2 (MPa)` en escala lineal (puede ser $\le 0$) —opcionalmente contrastando también el uso de `qt`—. El cambio $\Delta\text{RMSE} = \text{RMSE}_B - \text{RMSE}_A$ y el cambio en sesgo (`MBE`) se desglosan por categoría **`SBT`** para cuantificar si la presión de poros aporta valor real en arcillas/limos (`SBT 3–4`) frente a arenas drenadas (`SBT 5–6`).

### 3.4 Validación y métricas
- **Validación espacial anidada sin fuga:** **`Nested GroupKFold` (`5 × 4`)** agrupando por **`CPT_name`** (148 sondajes), con optimización de hiperparámetros mediante **Optuna** (30–50 *trials*, espacios regularizados) dentro del bucle interno para evitar sesgo de optimismo. Adicionalmente, se ejecuta `LeaveOneGroupOut` sobre `Destination (-)` (4 subcuencas) para evaluar transferibilidad regional.
- **Sensibilidad a ruido espacial:** Evaluación en `004` comparando subconjuntos por `Horizontal distance (m)` ($\le 2\text{ m}$, $\le 5\text{ m}$, $\le 10\text{ m}$ y sin filtro).
- **Métricas clave:**
  - **RMSE** ($\text{kN/m}^3$): Error cuadrático medio global y por `SBT`.
  - **MAE** ($\text{kN/m}^3$) y **P90 AE**: Error absoluto medio y percentil 90 de error absoluto.
  - **MBE (Sesgo medio):** $\overline{\hat{\gamma} - \gamma_{\text{lab}}}$. Métrica crítica porque el sesgo sistemático se acumula linealmente al integrar $\sigma_{v0}(z) = \int \gamma(z)\,dz$, mientras que el ruido aleatorio centrado tiende a cancelarse.
  - **$R^2$:** Coeficiente de determinación (métrica secundaria de referencia).

---

## 4. Contexto frente a Literatura Reciente

El antecedente más directo dentro del ecosistema de TU Graz es **Felić, Marzouk y Tschuchnigg (2025)** (ISGSR 2025), quienes usan `XGBoost` sobre `(Depth, qc, fs, Rf)` para predecir $\gamma_{\text{sat}}$, $s_u$ y $V_s/G_0$ dentro del marco APD. Dado que dicho estudio agradece a Simon Oberhollenzer por aportar parte de su base de laboratorio y utiliza Premstaller Geotechnik (`Oberhollenzer et al., 2021`) en su base sísmica, este repositorio transparenta ese linaje compartido y no compite por $R^2$, sino que profundiza en rigor espacial, descomposición del error y propagación vertical:

| Eje | Felić et al. (2025) (ISGSR 2025, 5 págs.) | Este estudio |
| :--- | :--- | :--- |
| **Foco y objetivo** | Estimación puntual multiparámetro ($\gamma_{\text{sat}}$, $s_u$, $V_s$/$G_0$) | Profundidad sobre $\gamma$: sesgo vs. dispersión, incertidumbre y propagación en diseño |
| **Base de laboratorio ($\gamma$)** | **384 pares** de $\gamma_{\text{sat}}$ (y 84 para $s_u$) | **1,182 pares válidos** en 148 sondajes (`CPT_name`) — **>3×** |
| **Base *in situ* de aplicación** | 300 sondajes sísmicos (21,760 filas para $V_s$) + 2 perfiles NGTS (`HALC11`, `ONSC08`) | **11,684 sondajes** (`CPT`/`CPTu`/`SCPT`/`SCPTu`) = **15,396,387 filas** |
| **Algoritmos evaluados** | Exclusivamente **1**: `XGBoost` | **5 familias**: empírico, `Ridge`, `SVR`, `RF_reg`, `LightGBM`, `XGBoost` |
| **Ablación instrumental (`u2`)** | No (solo `Depth`, $q_c$, $f_s$, $R_f$) | **Sí**: Modelo A universal vs. Modelo B (`+ u2`) desglosado por `SBT` |
| **Validación e hiperparámetros** | Split 80/20 + `10-fold CV` + Evolución Diferencial (`pymoo`), sin especificar agrupación por sondaje | **`Nested GroupKFold (5 × 4)`** por `CPT_name` + Optuna + sensibilidad por `Horizontal distance` y `Destination` |
| **Métricas reportadas** | Solo **$R^2$** ($\gamma_{\text{sat}}: 0.89$, $s_u: 0.63$, $V_s: 0.58$); validación visual en NGTS | `RMSE`, `MAE`, `P90 AE`, **`MBE`**, intervalos de incertidumbre y $R^2$ |
| **Propagación vertical** | $\sigma_v$ en $s_u$ calculado con el promedio empírico de C1 y C2 (no con el $\gamma_{\text{sat}}$ ML) | Integración explícita de $\hat{\gamma}$ hacia **$\sigma'_{v0}$, $I_c$ y $LPI$ (0–20 m)** |

---

## 5. Estructura de Carpetas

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

## 6. Requisitos e Instalación

Se recomienda utilizar un entorno virtual nativo de Python (`venv`) para mantener aisladas las dependencias.

### 6.1. Crear y activar el entorno virtual

**Linux / macOS / WSL2 (Ubuntu):**

```bash
cd cpt-gamma-propagation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
cd cpt-gamma-propagation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6.2. Reproducción del flujo

1. Colocar los archivos originales de `Dataset 1` y `Dataset 2` dentro de `data/` (no versionados en Git por tamaño y licenciamiento).
2. Ejecutar los notebooks en orden secuencial desde **`001`** hasta **`005`**, registrando salidas en `reports/` y artefactos de entrenamiento en `models/`.

## 7. Próximos Hitos[ ] 
- [ ] Completar 001b_EDA_DS2.ipynb (sensibilidad por Horizontal distance (m), coherencia $\gamma \approx \gamma_d(1+w/100)$, verificación $\gamma$ total vs. $\gamma_{\text{sat}}$ / suelos orgánicos y traslape 2D contra ds1_sample_eda.parquet).
- [ ] Ejecutar 002_ETL_Limpieza.ipynb y 003_Feature_Engineering.ipynb con reglas validadas (usando log10_qc en Modelo A y manejo seguro de Depth == 0).
- [ ] Correr el benchmark con Nested GroupKFold (5 × 4) + Optuna (Ridge, SVR, RF_reg, LightGBM, XGBoost), intervalos de incertidumbre y ablación de u2 por SBT en 004_Modelamiento_ML.ipynb.
- [ ] Ejecutar propagación vertical en $\sigma'_{v0}$, $I_c$ y $LPI$ (0–20 m) sobre Dataset 1 en 005_Propagacion_DS1.ipynb.

## Referencias principales

* Felić, H., Marzouk, I., & Tschuchnigg, F. (2025). *A data-driven approach for soil parameter determination using supervised machine learning*. Proceedings of the 9th International Symposium on Geotechnical Safety and Risk (ISGSR), Research Publishing, pp. 729–733. https://doi.org/10.3850/GRF-25280825_isgsr-156-P210-cd *(Repositorio: https://github.com/harifel/ISGSR25_DataDrivenSiteCharacterization/)*
* Lengkeek, H. J., & Brinkgreve, R. (2022). *CPT-based unit weight estimation extended to soft organic clays and peat: An update*. In L. Tonni & G. Gottardi (Eds.), Cone Penetration Testing 2022. https://doi.org/10.1201/9781003308829-71
* Oberhollenzer, S., Premstaller, M., Marte, R., Tschuchnigg, F., Erharter, G. H., & Marcher, T. (2021). *Cone penetration test dataset Premstaller Geotechnik*. Data in Brief, 34. https://doi.org/10.1016/j.dib.2020.106618
* Robertson, P. K., & Cabal, K. L. (2010). *Estimating soil unit weight from CPT 2010*. In P. K. Robertson & P. W. Mayne (Eds.), Proceedings of the 2nd International Symposium on Cone Penetration Testing.