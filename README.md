# ObesityIQ

ObesityIQ is a full-stack web application that classifies obesity levels from demographic, dietary, and lifestyle metrics using a trained scikit-learn `GradientBoostingClassifier`, paired with a Google Gemini chat assistant for personalized nutrition and lifestyle guidance.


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

1. The React frontend (`http://localhost:5173`) submits the 16 form inputs to `POST http://localhost:8000/predict`.
2. FastAPI applies the saved `IQRClipper`, binary mapping, and `ColumnTransformer`, runs inference with `gradientboosting_model.joblib`, and returns the predicted class, 7-class probabilities, and echoed `height`/`weight`.
3. `App.tsx` passes the prediction result into `ChatInterface`, which sends conversation history and `prediction_context` to `POST http://localhost:8000/chat`.
4. FastAPI constructs a system instruction with medical boundaries and the user's metrics/BMI, then proxies the conversation to the Google Gemini API.

## Project Structure

```text
.
├── main.py                                 # FastAPI server (/health, /predict, /chat)
├── shared.py                               # Shared IQRClipper transformer for training & inference
├── train_model.py                          # Offline training, CV comparison, and artefact export
├── helper.py                               # Exploratory data analysis helper utilities
├── requirements.txt                        # Python backend & ML runtime dependencies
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
    ├── index.html
    ├── package.json
    ├── tailwind.config.js
    ├── vite.config.ts
    └── src/
        ├── App.tsx
        ├── index.css
        ├── main.tsx
        ├── types/index.ts
        └── components/
            ├── PredictionForm.tsx
            └── ChatInterface.tsx
```

## Getting Started

### Prerequisites

- **Python 3.10+**
- **Node.js 18+** and npm
- A Google Gemini API key (required for the `/chat` endpoint)

### 1. Configure Environment Variables

Create a `.env` file in the project root (if you add a `.env.example` template, copy it with `cp .env.example .env`):

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Yes (for `/chat`) | — | Google Gemini API key |
| `GEMINI_MODEL` | Yes (for `/chat`) | — | Gemini model identifier (e.g., `gemini-2.5-flash`) |
| `MODELS_DIR` | No | `models` | Directory containing serialized `.joblib` artefacts |

Example `.env`:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
MODELS_DIR=models
```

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
npm install
npm run dev
```

- Frontend dev server: `http://localhost:5173`
- Production build: `npm run build` (runs `tsc && vite build`; preview with `npm run preview`)

### 4. Retrain the Model (Optional)

Pre-trained artefacts are included in `models/` so the backend runs out of the box. To retrain from `ObesityDataSet_raw_and_data_sinthetic.csv`:

```bash
pip install matplotlib seaborn
python3 train_model.py
```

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

## Disclaimer

This application is intended for informational and educational purposes only. Predictions and AI-generated chat responses are not medical diagnoses or prescriptions and must not be used as a substitute for advice from a qualified healthcare professional or registered dietitian.
