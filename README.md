# ObesityIQ

ObesityIQ is a full-stack web application that classifies obesity levels from demographic, dietary, and lifestyle metrics using a trained scikit-learn `GradientBoostingClassifier`, paired with a Google Gemini chat assistant for personalized nutrition and lifestyle guidance.

## Live Demo

- **Web App (Netlify):** https://obesitylevel.netlify.app
- **API Docs (Render):** https://obesitylevel-r0n3.onrender.com/docs

> **Note:** The backend runs on Render's free tier and spins down after inactivity. The first request after an idle period may take ~30–50 seconds to cold-start.

<!-- Screenshot placeholder: add docs/screenshot.png and replace this comment with ![ObesityIQ Screenshot](docs/screenshot.png) -->

## Key Features

- **16-Feature Health Metrics Form:** Interactive form covering demographics (`Gender`, `Age`, `Height`, `Weight`), eating habits (`FAVC`, `FCVC`, `NCP`, `CAEC`, `CH2O`, `SMOKE`, family history), and lifestyle (`SCC`, `FAF`, `TUE`, `CALC`, `MTRANS`).
- **7-Class Obesity Prediction:** Returns the predicted obesity category, confidence percentage, and top-5 class probability bars from the trained ML pipeline.
- **Context-Aware AI Chat:** Passes the user's height, weight, calculated BMI, predicted category, and top class probabilities to Google Gemini for tailored dietary and lifestyle suggestions.
- **Built-In Medical Safety Guardrails:** Injects role boundaries and a verbatim first-message medical disclaimer into the Gemini system instruction and highlights it in the chat UI.
- **Reproducible ML Training Pipeline:** Standalone `train_model.py` script with leakage-free preprocessing, 5-fold stratified cross-validation, and serialized `joblib` artefacts ready for inference.

## Tech Stack & Architecture

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS (`frontend/`)
- **Backend:** FastAPI, Uvicorn, Pydantic v2, `python-dotenv` (`main.py`)
- **ML Pipeline:** scikit-learn, pandas, NumPy, joblib (`train_model.py`, `shared.py`)
- **AI / LLM:** Google Gemini via the `google-genai` Python SDK

### Request Flow

1. The React frontend resolves the backend base URL from `VITE_API_URL` via `frontend/src/config/api.ts` (defaulting to `http://localhost:8000` locally) and submits the 16 form inputs to `POST {VITE_API_URL}/predict`.
2. FastAPI applies the saved `IQRClipper`, binary mapping, and `ColumnTransformer`, runs inference with `gradientboosting_model.joblib`, and returns the predicted class, 7-class probabilities, and echoed `height`/`weight`.
3. `App.tsx` passes the prediction result into `ChatInterface`, which sends conversation history and `prediction_context` to `POST {VITE_API_URL}/chat`.
4. FastAPI constructs a system instruction with medical boundaries and the user's metrics/BMI, then proxies the conversation to the Google Gemini API.

## Project Structure

```text
.
├── .env.example                            # Backend environment variable template
├── main.py                                 # FastAPI server (/health, /predict, /chat)
├── shared.py                               # Shared IQRClipper transformer for training & inference
├── train_model.py                          # Offline training, CV comparison, and artefact export
├── helper.py                               # Exploratory data analysis helper utilities
├── requirements.txt                        # Pinned Python backend & ML runtime dependencies
├── ObesityDataSet_raw_and_data_sinthetic.csv
├── models/                                 # Serialized pipeline artefacts & evaluation plots
│   ├── gradientboosting_model.joblib
│   ├── iqr_clipper.joblib
│   ├── label_encoder.joblib
│   ├── metadata.joblib
│   ├── preprocessor.joblib
│   ├── confusion_matrix.png
│   └── feature_importance.png
└── frontend/                               # React + TypeScript + Vite web client
    ├── .env.example                        # Frontend environment variable template
    ├── index.html
    ├── package.json
    ├── tailwind.config.js
    ├── vite.config.ts
    └── src/
        ├── App.tsx
        ├── index.css
        ├── main.tsx
        ├── vite-env.d.ts
        ├── config/api.ts
        ├── types/index.ts
        └── components/
            ├── PredictionForm.tsx
            └── ChatInterface.tsx
```

## Getting Started

### Prerequisites

- **Python 3.13** (matches the pinned ML runtime packages in `requirements.txt`—`scikit-learn==1.9.0`, `pandas==3.0.3`, `numpy==2.4.6`, `joblib==1.5.3`—used to serialize `models/*.joblib`)
- **Node.js 18+** and npm
- A Google Gemini API key (required for the `/chat` endpoint)

### 1. Configure Backend Environment Variables

Copy the root template and fill in your credentials:

```bash
cp .env.example .env
```

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Yes (for `/chat`) | — | Google Gemini API key |
| `GEMINI_MODEL` | Yes (for `/chat`) | — | Gemini model identifier (e.g., `gemini-2.5-flash`) |
| `MODELS_DIR` | No | `models` | Directory containing serialized `.joblib` artefacts |
| `ALLOWED_ORIGINS` | No | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated list of allowed CORS origins |

### 2. Run the Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

- API base URL: `http://localhost:8000`
- Interactive OpenAPI docs: `http://localhost:8000/docs`

### 3. Run the Frontend

In a separate terminal:

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

`frontend/.env.example` sets `VITE_API_URL=http://localhost:8000` (which is also the fallback default if unset).

- Frontend dev server: `http://localhost:5173`
- Production build: `npm run build` (runs `tsc && vite build`; preview with `npm run preview`)

### 4. Retrain the Model (Optional)

Pre-trained artefacts are included in `models/` so the backend runs out of the box. To retrain from `ObesityDataSet_raw_and_data_sinthetic.csv`:

```bash
pip install matplotlib seaborn
python3 train_model.py
```

## Deployment

The repository is configured for a split production deployment:

### Backend (Render)

- **Root Directory:** `.` (repository root)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Environment Variables:**
  - `GEMINI_API_KEY` — Google Gemini API key
  - `GEMINI_MODEL` — e.g., `gemini-2.5-flash`
  - `MODELS_DIR` — `models`
  - `ALLOWED_ORIGINS` — Deployed frontend origin (e.g., `https://obesitylevel.netlify.app`)
  - `PYTHON_VERSION` — `3.13.x` (to match pinned ML runtime versions in `requirements.txt`)

### Frontend (Netlify)

- **Base Directory:** `frontend`
- **Build Command:** `npm run build`
- **Publish Directory:** `dist`
- **Environment Variables:**
  - `VITE_API_URL` — Deployed Render backend URL (e.g., `https://obesitylevel-r0n3.onrender.com`)

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness probe returning service status, loaded model name, saved test metrics, and configured `gemini_model`. |
| `POST` | `/predict` | Validates 16 body-metric/lifestyle inputs, runs the preprocessing and classification pipeline, and returns the predicted class and 7-class probability distribution. |
| `POST` | `/chat` | Sends conversation history (plus optional `prediction_context` and `is_first_message` flag) to Google Gemini and returns the assistant reply and token usage. |

## Model & Dataset Notes

- **Dataset:** `ObesityDataSet_raw_and_data_sinthetic.csv` (target column: `NObeyesdad`). <!-- Add dataset source citation/link here if publishing publicly -->
- **Target Classes (7):** `Insufficient_Weight`, `Normal_Weight`, `Overweight_Level_I`, `Overweight_Level_II`, `Obesity_Type_I`, `Obesity_Type_II`, `Obesity_Type_III`.
- **Input Features (16):**
  - **Numeric (8):** `Age`, `Height`, `Weight`, `FCVC`, `NCP`, `CH2O`, `FAF`, `TUE`
  - **Binary (`yes`/`no`, 4):** `family_history_with_overweight`, `FAVC`, `SMOKE`, `SCC`
  - **Ordinal (2):** `CAEC`, `CALC` (`no`, `Sometimes`, `Frequently`, `Always`)
  - **Nominal (2):** `Gender`, `MTRANS`
- **Training Pipeline (`train_model.py`):** Performs a stratified 70% / 15% / 15% train/validation/test split before fitting transformers. Numeric features are clipped via `IQRClipper` (`shared.py`), binary fields are mapped to `0`/`1`, and `ColumnTransformer` handles imputation, ordinal/one-hot encoding, and `StandardScaler`. Compares `RandomForestClassifier` and `GradientBoostingClassifier` using 5-fold stratified cross-validation (`f1_weighted`) and exports the best model (`gradientboosting_model.joblib`), evaluation plots, and metadata to `models/`.
- **Saved Model Evaluation (`models/metadata.joblib`):** `GradientBoosting` achieved **96.53%** held-out test accuracy (`0.9653`) and **96.54%** weighted F1 (`0.9654`).

## Disclaimer

This application is intended for informational and educational purposes only. Predictions and AI-generated chat responses are not medical diagnoses or prescriptions and must not be used as a substitute for advice from a qualified healthcare professional or registered dietitian.
