# Patient Volume Forecasting and Disease Comorbidity Profiling

Folders `05_patient_volume_forecasting/` and `06_disease_comorbidity_profiling/` are standalone pipelines. Both read only `data/medis_jalan.csv`. They do not import `src`, do not load artifacts from other folders, and do not depend on each other.

The source dataset is outpatient visits from 5 July 2018 through 5 December 2019. After cleaning, 120,989 non-void visits remain. A visit is void when `FD_TGL_VOID` is not `3000-01-01`.

Run the notebooks in order, `01` through `05`, on the `oneforall` kernel. Notebooks `03` through `05` consume artifacts written by earlier notebooks into that folder's `hasil/` directory. `hasil/` is gitignored. Then run `06_prakiraan_4_minggu.py` in the volume folder, and `buat_laporan.py` in each folder to write `laporan.html`.

## Shared feature engineering

**Timezone.** `FS_JAM_MASUK` is treated as UTC (GMT+0) and shifted by +7 hours to Asia/Jakarta (GMT+7). If the shifted timestamp crosses midnight, the visit date rolls to the next calendar day. No timestamps failed to parse. 6,519 visits (5.4%) changed calendar day. After the shift, the peak hour is 07:00.

**De-identification.** Patient names and full doctor names are not exported. Each doctor code (`FS_KD_MEDIS`) maps to one `INISIAL_DOKTER`: the initials of the name tokens, with titles stripped (`DR`, `DRG`, `H`, `HJ`, `PROF`, and any token that starts with `SP`). There are 86 codes and 86 initials. Collisions get a numeric suffix, for example `SR2`. `FS_MR` is kept as the patient key, not as a display name.

## Time-based split

Model selection must not see future data. The series is split chronologically into three partitions before the final evaluation is computed.

| Partition | Date range | Role |
|---|---|---|
| Train | 5 July 2018 – 30 April 2019 | Fit the model |
| Validation | 1 May 2019 – 31 August 2019 | Select the model or `k` |
| Test | 1 September 2019 – 5 December 2019 | Score the locked choice once |

The test partition does not override the locked choice, even if another model scores better there. There is no second site. The test set is a later slice of the same file.

---

# 05 — Patient volume forecasting

Path: `05_patient_volume_forecasting/`

This pipeline forecasts daily visit volume for the hospital and for the six largest clinics, and checks whether a large clinic depends on a single doctor.

## Notebooks

1. `01_data_cleaning.ipynb` deduplicates registrations, drops void visits, applies the timezone shift and initials, and writes `hasil/05_visits_clean.csv`.
2. `02_eda_seasonality_capacity.ipynb` profiles monthly and weekday volume, the busiest doctor's share, volume when that doctor is absent, returning patients who stay with one doctor, and the GMT+7 hour distribution.
3. `03_forecasting_modeling.ipynb` fits the forecasts. The six clinics are chosen from train-period volume only.
4. `04_model_evaluation.ipynb` selects the winner from the validation partition only.
5. `05_external_evaluation.ipynb` scores that locked model on the test partition.
6. `06_prakiraan_4_minggu.py` forecasts 28 days after the last visit date with the locked method and writes `hasil/05_prakiraan_4_minggu.csv`. The XGBoost fit stays on data through 30 April 2019.
7. `buat_laporan.py` reads the locked artifacts, including that 28-day forecast, and writes `laporan.html`. It does not refit.

## Model

Missing calendar days are filled with 0 so the daily index is complete. Features are lagged only: visit counts at lags 1, 7, 14, and 28, a 7-day rolling mean shifted by one day, and sine/cosine encodings of day-of-week and month. Two separate `XGBRegressor` models are fit, one on hospital totals and one on a panel of the six clinics with series dummies. Clinic rows are not added into the hospital series, so visits are not double-counted.

Baselines are naive lag 7 (same weekday last week) and naive lag 1 (previous day). For each series, the winner is the model with the lowest validation MAE. MAPE is computed only on days with a non-zero count, because closed days are 0.

Hyperparameters: `n_estimators=300`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`, `objective=reg:squarederror`, `random_state=42`. No early stopping and no `eval_set`. The model scored on the test set is the one fit on train only. It is not refit on train plus validation.

## Locked results

On validation, the hospital series is won by naive lag 7 (MAE 59.97 visits per day). All six clinics are won by XGBoost.

On the test partition, the same winners still have the lowest MAE:

| Series | Locked model | Test MAE |
|---|---|---|
| Hospital | Naive lag 7 | 39.03 |
| Internal medicine (`DALAM`) | XGBoost | 5.52 |
| Dermatology (`KULIT DAN KELAMIN`) | XGBoost | 5.65 |
| Dental (`GIGI DAN MULUT`) | XGBoost | 6.65 |
| Pediatrics (`ANAK`) | XGBoost | 7.06 |
| Pulmonology (`PARU`) | XGBoost | 7.06 |
| Neurology (`SYARAF`) | XGBoost | 8.85 |

For hospital-wide staffing, copying last week's pattern beats XGBoost. For the six large clinics, XGBoost beats both naive baselines. Do not use the hospital XGBoost forecast for staffing.

Artifacts: `hasil/05_forecast_daily.csv`, `hasil/05_model_terpilih.csv`, `hasil/05_uji_luar.csv`.

---

# 06 — Disease comorbidity profiling

Path: `06_disease_comorbidity_profiling/`

This pipeline maps free-text diagnoses to canonical disease groups, then clusters patients who carry more than one mapped group.

## Notebooks

1. `01_data_cleaning_diagnosis.ipynb` maps diagnoses and writes `hasil/06_diagnosis_clean.csv`.
2. `02_eda_disease_distribution.ipynb` builds the monthly distribution, peak months, and doctor concentration on high-volume clinic–disease pairs. Monthly output is `hasil/06_disease_monthly.csv`.
3. `03_comorbidity_clustering.ipynb` fits K-Means on train patients only and persists centroids for `k` from 2 through 8.
4. `04_cluster_evaluation.ipynb` selects `k` from the validation partition.
5. `05_external_evaluation.ipynb` assigns test patients to the locked centroids.
6. `buat_laporan.py` reads the locked artifacts and writes `laporan.html`. Patient names are not shown. It does not refit.

The lookup table ships inside this folder: `kamus_diagnosa.csv` (277 aliases, 56 canonical groups) and `diagnosa.py`. A dictionary that fails validation stops the notebook. Unmatched text is labeled `TIDAK TERPETAKAN` and is excluded from clustering. Of 120,989 visits, 86,499 (71.49%) map to at least one group.

Matching is longest-alias-first with a word boundary. Aliases of length 3 or less must match exactly. New aliases are not added at runtime.

## Clustering

A patient is assigned to one partition by the date of their first visit.

- Train: first visit on or before 30 April 2019. Feature vectors use visits through that date only. 6,273 patients have at least two groups. Groups present in fewer than 1% of train comorbid patients are dropped, leaving 48 features.
- Validation: first visit from 1 May through 31 August 2019. Vectors stop at 31 August, so September diagnoses cannot influence `k`. 1,037 patients.
- Test: first visit after 31 August 2019. 896 patients.

Each patient is a binary vector. There is no `StandardScaler`. K-Means is fit on train patients (`random_state=42`, `n_init=10` on the `k` grid). Validation and test patients are assigned by nearest train centroid. The model is not refit. Locked `k` is the value with the highest validation silhouette: **k = 7** (silhouette 0.1707).

A persona is the two or three disease groups with the largest prevalence lift (cluster mean minus overall mean) on that partition. A persona is not the same thing as a co-occurrence pair.

## Locked results

Test silhouette is 0.1767. Clusters stay loose: a silhouette below 0.25 means the groups overlap. Read a persona as the diseases that stand out, not as a hard segment label.

| Cluster | Validation patients | Validation persona | Test patients | Top-3 set unchanged |
|---|---:|---|---:|---|
| 1 | 359 | Bronchitis + otitis + tuberculosis | 296 | No |
| 2 | 143 | Upper respiratory infection + fever + cerumen | 167 | No |
| 3 | 139 | Hypertension + coronary heart disease + stroke | 104 | Yes |
| 4 | 117 | Diabetes + hypertension + dyslipidemia | 75 | No |
| 5 | 123 | Dyspepsia + fever + vertigo | 139 | No |
| 6 | 94 | Dermatitis + fungal/parasitic skin infection + acne | 63 | No |
| 7 | 62 | Pulp necrosis + dental caries + pulpitis | 52 | Yes |

Two patterns hold on the test set: the cardiometabolic set (hypertension, coronary heart disease, and stroke) and the dental set (pulp necrosis, caries, and pulpitis). The other five personas shift, so they are not stable labels for new patients.

Artifacts: `hasil/06_k_selection.csv`, `hasil/06_centroids.csv`, `hasil/06_model_terpilih.csv`, `hasil/06_uji_luar.csv`, `hasil/06_uji_luar_ringkas.csv`.

## Dashboards

Each folder's `buat_laporan.py` only reads locked artifacts and writes `laporan.html`. It does not retrain and does not change the selected model or `k`. September–December figures in the report are the test scores.

## Protocol status

Both pipelines already followed the leakage rules in the decision-engine protocol: raw `data/medis_jalan.csv` is not overwritten, features stop at the prediction cutoff, and transformers are not fit on the full series before the split. Validation selects the forecast winner and `k`. The test partition scores that choice once.

Notebook `01` in each folder now records the decision, the target horizon, the cutoff, the field inventory, and the primary metric. Owner and a formal UU PDP purpose are unknown because they are not in the source file. `JAM_HILANG` flags a registration time that could not be parsed; the date is not shifted and the hour is not imputed. Folder 06 also flags an empty raw diagnosis with `DIAGNOSA_HILANG` and still labels unmatched text `TIDAK TERPETAKAN`. Visit counts and binary disease flags are not clipped. After cleaning, the notebook stops unless the trusted baseline still holds: 120,989 non-void visits, 5 July 2018 through 5 December 2019, and zero unparsed times.

Forecast evaluation reports a paired bootstrap 95% interval on MAE (2,000 resamples), the MAE gap against the other two candidates, and an effect size equal to that gap divided by the standard deviation of the paired daily absolute-error differences. The share of open days whose absolute error is within 20% of that day's count is reported with a Wilson 95% interval. The locked model is still the one with the lowest validation MAE.

Cluster evaluation reports, for each persona disease, prevalence with a Wilson 95% interval, lift versus patients outside the cluster with a Newcombe interval, and Cohen's h. The locked silhouette has a bootstrap 95% interval. On the test partition, each validation persona disease is checked again for whether its lift interval excludes zero. `k` stays the validation maximum.

These skill steps stay unused because they would weaken the pipelines: a random `train_test_split`, a scikit-learn `Pipeline` with target encoding or `StandardScaler`, PCA, winsorizing daily counts, a live A/B test, and a production monitor. There is no deployed model and no second site.
