# ☀️ Solar Irradiance Predictor  
### 🌍 AI & Hybrid Models for Accurate and Explainable Solar Irradiance Prediction  

This project is a **Streamlit web application** that predicts **solar irradiance (W/m²)** using advanced machine learning ensembles such as **LightGBM**, **XGBoost**, **CatBoost**, **Random Forest**, and more.  

It provides **interactive Exploratory Data Analysis (EDA)**, **feature engineering**, **model comparison**, **performance visualization**, and **real-time prediction capabilities** — all within a user-friendly interface.  

---

## 🚀 Features  

### ✅ Upload & Analyze Solar Data  
- Upload one or multiple CSV files of solar plant data  
- Automated data cleaning and feature extraction  
- Memory usage and missing value analysis  
- Data type summary and dataset statistics  

### ✅ Comprehensive EDA  
- Statistical summaries and correlation matrices  
- Target variable distribution visualization  
- Time series and hourly pattern analysis  
- Temperature vs Irradiance relationship plots  

### ✅ Advanced Feature Engineering  
- Automatic extraction of temporal, temperature-based, and lag features  
- Intelligent handling of missing data  
- Time-series-aware train-test splitting  

### ✅ Multi-Model Ensemble Training  
- Supports models like **LightGBM, XGBoost, CatBoost, Random Forest, Ridge, Lasso**, and more  
- Evaluation metrics: **RMSE**, **MAE**, **R²**, and **MAPE**  
- Visual comparison of model performance with plots and rankings  

### ✅ Interactive Results & Visualization  
- Performance summary tables and ranked comparisons  
- RMSE and R² score plots  
- Prediction vs Actual scatter plots  
- Residual and error distribution visualization  
- Time series prediction charts  

### ✅ Prediction Dashboard  
- Predict solar irradiance from new input data  
- Supports both manual entry and dataset-based prediction  
- Displays confidence level based on model’s R² score  

### ✅ Model Export  
- Download the trained **best model** as a `.pkl` file for reuse or deployment  

---

## 🧠 Machine Learning Models Used  

| **Category** | **Models** |
|---------------|------------|
| **Tree-based Ensembles** | LightGBM, XGBoost, CatBoost, Random Forest, Extra Trees, Gradient Boosting |
| **Linear Models** | Ridge, Lasso, ElasticNet |
| **Others (Full Mode)** | AdaBoost, Decision Tree, KNN |

---

## 🧩 Tech Stack  

| **Component** | **Technology** |
|----------------|----------------|
| **Frontend / UI** | Streamlit |
| **Backend / ML Engine** | Python (scikit-learn, LightGBM, XGBoost, CatBoost) |
| **Visualization** | Matplotlib, Seaborn |
| **Data Handling** | Pandas, NumPy |
| **Model Export** | Pickle serialization (.pkl files) |

---

## Architecture

```mermaid
flowchart LR
    subgraph v1["v1 Streamlit app"]
        UI["Streamlit UI<br/>app.py"]
        ENS["Multi-model training and EDA<br/>SolarIrradiancePredictor"]
        PKL["Exported model<br/>.pkl download"]
        UI --> ENS --> PKL
    end
    subgraph v2["v2 forecast API solarcast"]
        CSV["Plant sensor CSV"]
        TRAIN["train.py"]
        FEAT["features.py<br/>lags and time of day"]
        MODEL["model.py Forecaster<br/>GBM p10 p50 p90 at 15 min, 1 h, 3 h"]
        FILE["solar_model.joblib<br/>and .sha256"]
        API["FastAPI api.py"]
        LIVE["live.py<br/>10 min cache"]
        BRIEF["brief.py Briefer"]
        LLM["llm.py<br/>optional LLM"]
        CSV --> TRAIN --> MODEL
        MODEL --> FILE
        FILE -->|"sha256 checked load"| API
        API -->|"POST /forecast"| MODEL
        MODEL -.->|"build features"| FEAT
        API -->|"GET /forecast/live"| LIVE
        LIVE -->|"fetch"| OM["Open-Meteo API"]
        LIVE -->|"past readings"| API
        API --> BRIEF
        BRIEF -.->|"optional reword"| LLM
    end
    CLIENT["Client"] --> API
```

- **v1 Streamlit app**: `app.py` (UI plus the `SolarIrradiancePredictor` class: EDA, feature engineering, multi-model training, pickle export).
- **Forecast API**: `solarcast/api.py` (FastAPI: `/health`, `POST /forecast`, `GET /forecast/live`).
- **Model and features**: `solarcast/model.py` (quantile gradient boosting per horizon, sha256-checked joblib load/save), `solarcast/features.py`, `solarcast/data.py`, trained via `solarcast/train.py`.
- **Live data**: `solarcast/live.py` (Open-Meteo fetch, 10 minute cache, stale fallback).
- **Operator note**: `solarcast/brief.py` and `solarcast/llm.py` (rule text, optionally reworded by an OpenAI-compatible LLM when configured).

## ⚙️ Installation & Setup  

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/Hybrid-ML-Pipeline-for-Solar-Irradiance-Prediction.git
   cd Hybrid-ML-Pipeline-for-Solar-Irradiance-Prediction

---

## v2: horizon-aware forecast API (`solarcast/`)

```bash
pip install -r requirements-api.txt
python -m solarcast.train --csv Plant_1_Weather_Sensor_Data.csv    # evaluation, then fits and saves
python -m solarcast.api                                              # http://127.0.0.1:8000/docs  (POST /forecast)
```

`POST /forecast` takes the recent 15-minute readings (ambient temperature, module temperature, irradiation) and returns forecasts for **15 min, 1 h and 3 h ahead**, each with an 80% range (quantile models) and a short operator note. An optional LLM (`LLM_PROVIDER`: Ollama, Groq, Gemini, OpenRouter; see `.env.example`) may reword the note but must keep every number and add none, otherwise the rule text is returned. Model files are sha256-checked before loading.

### Live data (Open-Meteo, free, no key)

`GET /forecast/live?lat=14.9&lon=78.2` pulls the last ~26 hours of 15-minute irradiance and air temperature for any location
from [Open-Meteo](https://open-meteo.com/) and returns the same 15 min / 1 h / 3 h forecasts, plus the provider's own forecast
for comparison. Responses are cached for 10 minutes and served marked `stale` if the provider is down (502 if there is nothing cached).

**Read the caveat in each response.** Open-Meteo gives modelled *global horizontal* radiation, not the plant's plane-of-array sensor the model
was trained on, and module temperature is **estimated** from air temperature and irradiance (NOCT model). Absolute levels can therefore differ;
this has not been validated against a live plant. For a calibrated forecast, send your own sensor readings to `POST /forecast`.

### What the original app got wrong (measured on `Plant_1_Weather_Sensor_Data.csv`)

| Issue in `app.py` | Effect |
|---|---|
| `pd.to_datetime(..., format='mixed', dayfirst=True)` on ISO timestamps (`2020-06-05`) | Month and day are swapped whenever the day is <= 12: **1,055 of 3,182 timestamps were scrambled** (the 34-day file appears to span Jan-Dec 2020). Hour/day-of-year/month features were then wrong. |
| Calendar features (`month`, `quarter`, `week_of_year`, `day_of_year`) | The data covers 34 days, so these cannot generalise to other seasons. |
| Lags by **row** (`shift`) and `dropna` | The file has 82 missing 15-minute slots; shifting rows across a gap silently misaligns "previous step". v2 uses a regular 15-minute index. |
| One setup, no baselines | With lag-1 irradiation as input the task is effectively 15-minute persistence: a random forest reaches the same R2 (0.912) as just repeating the last value. The model only earns its keep at longer horizons. |
| Scores include night | 45% of rows are exactly 0, which flatters R2/MAE. v2 reports daytime-only. |

v2 results (chronological split by whole days: 27 train, 7 test days; **daytime** MAE in kW/m2):

| Horizon | Model | Persistence | Same time yesterday | Skill vs best baseline | 80% range coverage |
|---|---|---|---|---|---|
| 15 min | 0.070 | 0.078 | 0.141 | +11% | 88% |
| 1 h | 0.104 | 0.152 | 0.141 | +27% | 92% |
| 3 h | 0.126 | 0.291 | 0.141 | +11% | 94% |

Caveat: 34 days is a very small dataset and the test window is only 7 days, so treat these as indicative. Longer, multi-season data (and numerical weather forecasts as inputs) would be needed for day-ahead forecasting. Gradient boosting replaces the 12-model zoo, and the Streamlit app (`app.py`) is unchanged.

```bash
pip install -r requirements-dev.txt && python -m pytest     # 10 tests, synthetic data, no CSV needed
```
