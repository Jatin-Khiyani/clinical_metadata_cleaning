# IBD Microbiome Metadata — Data Cleaning & Preparation

**Dataset:** HMP2 Metadata (IBDMDB, 2018)  
**Goal:** Produce a clean, fully numerical dataset ready for a machine learning pipeline  
**Course:** Data Cleaning and Preparation

---

## Overview

This project performs end-to-end data cleaning on a subset of the HMP2 longitudinal IBD metadata. The dataset tracks gut microbiome samples from patients with Crohn's Disease (CD), Ulcerative Colitis (UC), and healthy controls over multiple clinical visits.

The cleaning pipeline covers type conversion, outlier detection, missingness analysis (MCAR/MAR), and MICE imputation — every decision grounded in clinical context rather than applied mechanically.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ibd-data-cleaning.git
cd ibd-data-cleaning
```

### 2. Create and activate the environment

```bash
python -m venv .env
source .env/bin/activate        # macOS / Linux
.env\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Select the kernel in Jupyter

```bash
jupyter notebook
```

Inside the notebook, go to **Kernel → Change Kernel** and select the `.env` virtual environment you just created.

### 5. Run the notebook

Go to **Cell → Run All** or step through each cell manually. The raw data file `hmp2_metadata_2018-08-20.csv` must be placed in the project root before running.

---

## Dataset

Source: [ibdmdb.org](https://ibdmdb.org)  
Original dimensions: **5,533 rows × 490 columns**  
Working subset: **15 columns**, selected for variety of datatypes, controlled missingness, and opportunity for outlier detection.

| Column                     | Null % | Type       | Notes                                                   |
| -------------------------- | ------ | ---------- | ------------------------------------------------------- |
| diagnosis                  | 0.0%   | Nominal    | Target variable — CD, UC, nonIBD                        |
| sex                        | 0.0%   | Binary     | Biological sex                                          |
| race                       | 0.0%   | Nominal    | Self-reported; heavily imbalanced (~90% White)          |
| Antibiotics                | 0.0%   | Binary     | Active antibiotic use at visit                          |
| visit_num                  | 0.0%   | Integer    | Sequential visit number                                 |
| consent_age                | 1.1%   | Continuous | Age at enrollment                                       |
| Education Level            | 2.1%   | Ordinal    | Highest attainment                                      |
| week_num                   | 4.7%   | Integer    | Study week; contains impossible negatives               |
| Age at diagnosis           | 25.0%  | Continuous | Age at IBD onset                                        |
| baseline_montreal_location | 57.1%  | Nominal    | Disease location (MNAR — baseline only)                 |
| hbi                        | 61.2%  | Score      | Harvey-Bradshaw Index — CD only (MNAR)                  |
| sccai                      | 75.9%  | Score      | Simple Clinical Colitis Activity Index — UC only (MNAR) |
| CRP (mg/L)                 | 87.9%  | Continuous | Inflammation biomarker; extreme outliers                |
| BMI                        | 96.8%  | Continuous | Retained only to demonstrate extreme missingness        |
| fecalcal_ng_ml             | 97.8%  | Continuous | Same — dropped after justification                      |

---

## Pipeline

### 1. Type Conversion & Encoding

All columns must be numerical for the ML pipeline. Each variable was encoded based on what it actually represents — not just what was convenient.

**Target variable — `diagnosis`**  
Simple integer label encoding: `CD=0, UC=1, nonIBD=2`. No ordinal meaning intended — these are class labels.

**Binary columns — `Antibiotics`, `sex`**  
Mapped explicitly: `Yes/Male → 1`, `No/Female → 0`. Used `.map()` rather than `LabelEncoder` to stay explicit about which category gets which value.

**Ordinal encoding — `Education Level`**  
Eight levels mapped 0–7 following the educational hierarchy. `'Unknown/Not Reported'` converted to `NaN` before encoding — it is missing data, not a valid category. `Associate degree` (n=5) retained in the hierarchy despite low frequency.

**One-hot encoding — `baseline_montreal_location`**  
Nominal with no meaningful order. Multi-label entries like `'L1+L4'` handled with `str.get_dummies(sep='+')`, which correctly sets both `L1` and `L4` to 1 for those rows. Verified counts match the original `value_counts` exactly.

**Race consolidation**  
~90% of patients are White. Keeping fine-grained minority categories would give the model almost nothing to learn from them. Consolidated all non-White groups into `'Other'`, then binary encoded: `White=0, Other=1`. A trade-off — loses granularity but is more honest than pretending the groups are adequately represented.

---

### 2. Format Fixes

**Negative week numbers**  
`week_num` had a minimum of -4. Impossible in a longitudinal study where week 0 is the baseline visit. 55 rows affected — replaced with `NaN` for imputation to handle.

**CRP sentinel values**  
34 rows had `CRP (mg/L) == 999.0`, a common placeholder in medical records for unmeasured values. Retained at this stage and revisited during outlier detection rather than removed blindly.

---

### 3. Data Leakage Check

HBI is a Crohn's-only score; SCCAI is UC-only. They should never both be populated for the same patient.

```
               HBI Fill Rate (%)   SCCAI Fill Rate (%)
CD             79.49               2.83
UC             0.86                83.60
Healthy        0.00                0.00
```

A small number of cross-contaminated rows existed — HBI filled for UC patients and vice versa. These were set to `NaN` before any further analysis. Clinically meaningless values should not be imputed; they should be removed.

---

### 4. Outlier Detection

Three variables selected for outlier analysis: HBI, CRP, and SCCAI.

**Scatter plots**

![HBI scatter](graphs/scatter_plot_hbi.png)  
HBI values are almost entirely CD patients, concentrated between 0–6 with a handful of points above 10. Nothing that screams data entry error — these could be genuine severe cases.

![CRP scatter](graphs/scatter_plot_crp.png)  
CRP shows a clear two-tier structure: the vast majority clustered near zero and a small cluster pinned at exactly 1000. Those 1000-level values are almost certainly the sentinel entries identified earlier.

**Histograms**

![HBI histogram](graphs/histogram_hbi.png)  
Right-skewed with a long tail. The bulk of visits fall in the 0–5 range, consistent with a patient cohort that is mostly in remission or mild activity at any given visit.

![SCCAI histogram](graphs/histogram_sccai.png)  
Similar shape — most UC visits recorded low disease activity. The discrete nature of the score (integer-valued) creates visible bands in the histogram.

**Box plots**

![CRP box plot](graphs/box_plot_crp.png)  
The raw CRP box plot is almost unreadable — the extreme values compress the entire IQR into a thin line at the bottom of the axis. This is exactly the kind of distribution that calls for a log transform.

![HBI box plot](graphs/box_plot_hbi.png)  
CD patients show outliers above ~8, UC has almost no data (correctly, after the leakage fix), and Healthy controls show nothing.

![SCCAI box plot](graphs/box_plot_sccai.png)  
UC outliers appear above ~6. Since SCCAI is a bounded clinical score, these represent genuinely severe colitis activity rather than errors.

**CRP — log scale**

![CRP log transform](graphs/box_plot_crp_log_transform.png)  
Log scale makes the distribution legible. CD sits higher than UC, and Healthy controls cluster tightly at very low values — a pattern that makes clinical sense. CD typically drives more systemic inflammation than UC.

**Decision: no outliers removed.**  
This is medical data. A CRP near 1000 mg/L may look extreme statistically but could represent a genuine severe flare. Removing it on purely statistical grounds would bias the model against the most unwell patients. The log transform handles skewness without discarding data.

---

### 5. Correlation Matrix

![Correlation heatmap](graphs/corr_hbi_crp_sccai.png)

| Pair         | Correlation             |
| ------------ | ----------------------- |
| HBI vs CRP   | -0.2 (weak negative)    |
| CRP vs SCCAI | -0.036 (negligible)     |
| HBI vs SCCAI | — (structurally absent) |

HBI and SCCAI are never both present for the same patient by design, so their correlation is meaningless. The weak negative between HBI and CRP is counterintuitive — you might expect inflammation to track with disease activity score — but CRP is measured selectively and its missingness is non-random, which distorts any naive correlation.

---

### 6. Missingness Analysis — MCAR vs MAR

Used the **Mann–Whitney U test** to compare the distribution of other variables between rows where a column is missing vs. observed. `p < 0.05` indicates missingness depends on those variables → MAR.

**CRP missingness**

| Variable  | p-value  | Interpretation |
| --------- | -------- | -------------- |
| week_num  | 9.9e-137 | Strongly MAR   |
| visit_num | 3.8e-136 | Strongly MAR   |
| diagnosis | 4.4e-25  | MAR            |
| sex       | 0.30     | No dependency  |
| race      | 0.32     | No dependency  |

CRP is collected selectively — more likely to be ordered later in the study and for specific diagnosis groups. Clearly not MCAR.

**Age at diagnosis missingness**

| Variable    | p-value              |
| ----------- | -------------------- |
| diagnosis   | 0.00                 |
| L3          | 2.1e-124             |
| L4          | 2.1e-91              |
| consent_age | 0.32 (no dependency) |

Missingness is almost entirely driven by diagnosis group and disease location — both structural factors. Strong MAR.

**Kendall-Tau — direction of association**

The Mann-Whitney test tells you _whether_ missingness is associated with other variables; Kendall-Tau tells you _which direction_.

![CRP Kendall-Tau](graphs/kandall_tau_crp.png)  
`week_num` and `visit_num` show strong positive tau — CRP missingness increases with study progression. Location variables L3 and L4 show negative tau, meaning patients with those locations are more likely to have CRP recorded.

![Education Level Kendall-Tau](graphs/kendall_tau_education_level.png)  
`consent_age` has the strongest positive association. Younger patients are more likely to have education level missing — a 14-year-old hasn't finished school yet, so the field may simply have been left blank.

![Age at Diagnosis Kendall-Tau](graphs/kendall_tau_age_at_dignosis.png)  
`diagnosis` dominates with tau ≈ 0.74. Healthy controls have no disease onset age by definition — this is structural missingness, not random noise.

**HBI and SCCAI — structural MNAR**  
Not tested globally. HBI only exists for CD; SCCAI only exists for UC. Missingness is determined by study design. The MCAR test was run _within_ each relevant diagnosis group separately.

Within CD patients, HBI missingness depends strongly on `visit_num` (tau ≈ -0.22) and `week_num` (tau ≈ -0.21) — scores are more likely to be recorded in earlier visits. Still MAR within the CD subgroup.

**Conclusion: all variables are MAR.** Simple mean/median imputation is ruled out.

---

### 7. MICE Imputation

**Method:** Multivariate Imputation by Chained Equations (`IterativeImputer`, scikit-learn) with a `RandomForestRegressor` as the internal estimator.

Why Random Forest over the default linear model: the dataset mixes continuous, ordinal, binary, and integer variables with non-linear relationships. A linear model would force linearity assumptions onto relationships that don't warrant them.

**Global imputation** (consent_age, week_num, Education Level, CRP, Age at diagnosis for IBD patients):  
A `CRP_was_missing` indicator column was added _before_ imputation — this preserves the information that a value was originally absent, which can itself be a predictive feature downstream.

**Stratified imputation** (HBI and SCCAI):  
HBI imputed within CD patients only. SCCAI imputed within UC patients only. Running MICE across all patients would let healthy controls influence a CD-specific clinical score — clinically wrong even if statistically valid. Age at diagnosis left as `NaN` for Healthy controls intentionally.

**Post-imputation validation:**

![SCCAI imputation](graphs/mice_imputation_sccai.png)  
Imputed SCCAI values (red) are distributed across the same range as observed values (blue) without forming obvious clusters. The score stays within the clinically valid 0–12 band.

![HBI imputation](graphs/mice_imputation_hbi.png)  
Same pattern for HBI — imputed values blend into the observed distribution. Values are clipped at 0 to prevent the imputer from producing negative scores.

---

## Final Dataset

| Metric           | Original | Selected Subset | After Cleaning              |
| ---------------- | -------- | --------------- | --------------------------- |
| Rows             | 5,533    | 5,533           | 5,533                       |
| Columns          | 490      | 15              | 17                          |
| All-numeric      | No       | No              | Yes                         |
| Missing values   | Many     | Up to 97.8%     | Structural only (HBI/SCCAI) |
| Outliers removed | —        | —               | No — clinical justification |

Columns added: `L1`, `L2`, `L3`, `L4` (from one-hot encoding), `CRP_was_missing`  
Columns dropped: `BMI` (96.8% missing), `fecalcal_ng_ml` (97.8% missing)

---

## Transformation Summary

| Step | Column(s)                               | Action                                   |
| ---- | --------------------------------------- | ---------------------------------------- |
| 1    | diagnosis                               | Label encoded: CD=0, UC=1, nonIBD=2      |
| 2    | week_num, Age at diagnosis, consent_age | Float → Int64 (nullable)                 |
| 3    | Antibiotics, sex                        | Binary encoded: Yes/Male=1, No/Female=0  |
| 4    | Education Level                         | Ordinal encoded 0–7; Unknown → NaN       |
| 5    | race                                    | Consolidated White/Other; binary encoded |
| 6    | week_num                                | Negative values → NaN                    |
| 7    | baseline_montreal_location              | One-hot encoded → L1, L2, L3, L4         |
| 8    | hbi (UC rows), sccai (CD rows)          | Set to NaN — data leakage correction     |
| 9    | BMI, fecalcal_ng_ml                     | Dropped — >95% missing                   |
| 10   | CRP (mg/L)                              | log1p transform                          |
| 11   | All MAR columns                         | MICE with Random Forest                  |
| 12   | Age at diagnosis                        | MICE within CD + UC only                 |
| 13   | hbi                                     | MICE within CD only                      |
| 14   | sccai                                   | MICE within UC only                      |

---

## Limitations

- **Race consolidation** loses granularity. With ~10% non-White patients, fine-grained encoding is statistically impractical but does reduce nuance.
- **HBI and SCCAI** remain structurally missing for Healthy controls. Any downstream model needs to handle this — fill with 0 or use a tree-based model that tolerates `NaN` natively.
- **CRP sentinel values** (999 mg/L) were not removed. If confirmed as placeholders rather than genuine measurements, they should be treated as missing before modeling.
- **Diagnosis imbalance** (CD: 48%, UC: 27%, Healthy: 24%) is a modeling problem, not a cleaning problem — address it during training with class weights or resampling.

---

## Repository Structure

```
ibd-data-cleaning/
├── hmp2_metadata_2018-08-20.csv   # Raw data (not included — download from ibdmdb.org)
├── Data_Cleaning_Project.ipynb    # Main notebook
├── requirements.txt
├── graphs/
│   ├── scatter_plot_hbi.png
│   ├── scatter_plot_sccai.png
│   ├── scatter_plot_crp.png
│   ├── histogram_hbi.png
│   ├── histogram_sccai.png
│   ├── histogram_CRP.png
│   ├── box_plot_hbi.png
│   ├── box_plot_sccai.png
│   ├── box_plot_crp.png
│   ├── box_plot_crp_log_transform.png
│   ├── corr_hbi_crp_sccai.png
│   ├── kandall_tau_crp.png
│   ├── kendall_tau_education_level.png
│   ├── kendall_tau_age_at_dignosis.png
│   ├── mice_imputation_hbi.png
│   └── mice_imputation_sccai.png
└── README.md
```

---

## Data Source

Franzosa EA et al. (2019). Gut microbiome structure and metabolic activity in inflammatory bowel disease. _Nature Microbiology_, 4, 293–305.  
Dataset available at [ibdmdb.org](https://ibdmdb.org).
