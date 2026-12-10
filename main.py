"""FastAPI backend for obesity level classification and Gemini-powered nutrition chat.

Artefact load order mirrors train_model.py:
  IQRClipper -> binary map -> ColumnTransformer -> model -> LabelEncoder (inverse)
"""

import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from google import genai
from google.genai import types
from shared import IQRClipper  # noqa: F401 — must be importable for joblib unpickling

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("obesity_api")

BASE_DIR = Path(__file__).resolve().parent
_models_dir_env = Path(os.getenv("MODELS_DIR", "models"))
MODELS_DIR   = _models_dir_env if _models_dir_env.is_absolute() else (BASE_DIR / _models_dir_env).resolve()
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
BINARY_MAP   = {"yes": 1, "no": 0}

DEFAULT_ALLOWED_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
ALLOWED_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS).split(",")
    if origin.strip()
]

gemini_api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=gemini_api_key) if gemini_api_key else None

artefacts: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all ML artefacts once at startup; release on shutdown."""
    logger.info("Loading ML artefacts from '%s' …", MODELS_DIR)
    try:
        artefacts["label_enc"]    = joblib.load(MODELS_DIR / "label_encoder.joblib")
        artefacts["clipper"]      = joblib.load(MODELS_DIR / "iqr_clipper.joblib")
        artefacts["preprocessor"] = joblib.load(MODELS_DIR / "preprocessor.joblib")
        artefacts["model"]        = joblib.load(MODELS_DIR / "gradientboosting_model.joblib")
        artefacts["metadata"]     = joblib.load(MODELS_DIR / "metadata.joblib")
        logger.info(
            "Artefacts loaded. Model: %s | Test F1: %.4f",
            artefacts["metadata"]["model_name"],
            artefacts["metadata"]["test_f1"],
        )
    except FileNotFoundError as exc:
        logger.critical("Missing artefact file: %s — run train_model.py first.", exc)
        raise RuntimeError(str(exc)) from exc
    yield
    artefacts.clear()
    logger.info("Artefacts released.")


app = FastAPI(
    title="Obesity Level Classifier API",
    description=(
        "Predict obesity classification from body metrics "
        "and chat with an AI nutrition assistant powered by Google Gemini."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    """Raw user body-metric inputs — mirrors the original dataset columns."""

    Gender: Literal["Male", "Female"] = Field(..., description="Biological sex")
    Age:    float = Field(..., ge=1,   le=120, description="Age in years")
    Height: float = Field(..., ge=0.5, le=2.5, description="Height in metres")
    Weight: float = Field(..., ge=10,  le=300, description="Weight in kg")

    family_history_with_overweight: Literal["yes", "no"] = Field(
        ..., description="Family history of overweight"
    )
    FAVC: Literal["yes", "no"] = Field(
        ..., description="Frequent consumption of high-caloric food"
    )
    FCVC: float = Field(..., ge=1, le=3, description="Frequency of vegetable consumption (1–3)")
    NCP:  float = Field(..., ge=1, le=4, description="Number of main meals per day (1–4)")
    CAEC: Literal["no", "Sometimes", "Frequently", "Always"] = Field(
        ..., description="Consumption of food between meals"
    )
    SMOKE: Literal["yes", "no"] = Field(..., description="Smoker?")
    CH2O:  float = Field(..., ge=1, le=3, description="Daily water intake in litres (1–3)")

    SCC: Literal["yes", "no"] = Field(..., description="Monitors calorie consumption?")
    FAF: float = Field(..., ge=0, le=3,   description="Physical activity frequency (0–3 days/wk)")
    TUE: float = Field(..., ge=0, le=2,   description="Time using technology devices (0–2 hrs)")
    CALC: Literal["no", "Sometimes", "Frequently", "Always"] = Field(
        ..., description="Alcohol consumption frequency"
    )
    MTRANS: Literal[
        "Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"
    ] = Field(..., description="Primary mode of transportation")

    model_config = {"json_schema_extra": {
        "example": {
            "Gender": "Female", "Age": 25, "Height": 1.65, "Weight": 70,
            "family_history_with_overweight": "yes", "FAVC": "yes",
            "FCVC": 2, "NCP": 3, "CAEC": "Sometimes", "SMOKE": "no",
            "CH2O": 2, "SCC": "no", "FAF": 1, "TUE": 1,
            "CALC": "Sometimes", "MTRANS": "Public_Transportation",
        }
    }}


class PredictResponse(BaseModel):
    predicted_class:  str
    probabilities:    dict[str, float]
    model_name:       str
    model_test_f1:    float
    height: float | None = Field(None, description="User height in metres (forwarded from /predict input)")
    weight: float | None = Field(None, description="User weight in kg (forwarded from /predict input)")


class ChatMessage(BaseModel):
    role:    Literal["user", "assistant", "model", "system"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(
        ..., min_length=1, description="Conversation history (user turn last)"
    )
    prediction_context: PredictResponse | None = Field(
        None,
        description="Optional: include a /predict result so the assistant can reference it",
    )
    is_first_message: bool = Field(
        False,
        description="Set to True for the very first user turn so the AI opens with the mandatory medical disclaimer.",
    )


class ChatResponse(BaseModel):
    reply:        str
    model_used:   str = "gemini-2.5-flash"
    total_tokens: int | None = None


def preprocess_input(data: PredictRequest) -> np.ndarray:
    """Transform a PredictRequest into the feature array expected by the model."""
    meta  = artefacts["metadata"]
    row   = data.model_dump()

    df = pd.DataFrame([row])
    df = artefacts["clipper"].transform(df)

    for col in meta["binary_cols"]:
        df[col] = df[col].map(BINARY_MAP)

    X = artefacts["preprocessor"].transform(df)
    return X


@app.get("/health", tags=["Utility"])
async def health():
    """Liveness probe — returns model name and evaluation metrics."""
    meta = artefacts.get("metadata", {})
    return {
        "status":        "ok",
        "model":         meta.get("model_name"),
        "test_accuracy": meta.get("test_accuracy"),
        "test_f1":       meta.get("test_f1"),
        "gemini_model":  GEMINI_MODEL,
    }


@app.post("/predict", response_model=PredictResponse, tags=["ML"])
async def predict(request: PredictRequest):
    """
    Classify obesity level from body metrics.

    Returns the predicted class label plus a probability distribution over
    all 7 obesity categories.
    """
    try:
        X = preprocess_input(request)
    except Exception as exc:
        logger.exception("Preprocessing error")
        raise HTTPException(status_code=422, detail=f"Preprocessing failed: {exc}") from exc

    model     = artefacts["model"]
    label_enc = artefacts["label_enc"]
    metadata  = artefacts["metadata"]

    pred_idx    = model.predict(X)[0]
    pred_proba  = model.predict_proba(X)[0]
    pred_class  = label_enc.inverse_transform([pred_idx])[0]
    class_names = label_enc.classes_

    probabilities = {
        cls: round(float(prob), 4)
        for cls, prob in zip(class_names, pred_proba)
    }

    logger.info("Prediction: %s (p=%.3f)", pred_class, probabilities[pred_class])

    return PredictResponse(
        predicted_class=pred_class,
        probabilities=probabilities,
        model_name=metadata["model_name"],
        model_test_f1=metadata["test_f1"],
        height=request.Height,
        weight=request.Weight,
    )


@app.post("/chat", response_model=ChatResponse, tags=["AI Chat"])
async def chat(request: ChatRequest):
    """Proxy chat messages to Google Gemini with health context and safety instructions."""
    gemini_client = client
    if gemini_client is None and os.environ.get("GEMINI_API_KEY"):
        gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    if not gemini_client:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not set. Configure it as an environment variable or in a .env file.",
        )

    system_instruction = (
        "You are an empathetic, evidence-based AI nutrition and health assistant "
        "specializing in lifestyle, physical activity, and weight management.\n\n"
        "ROLE & BOUNDARIES:\n"
        "- You are NOT a doctor and do NOT provide medical diagnoses or prescriptions.\n"
        "- All advice is educational and informational only.\n"
        "- Always advise users to consult qualified physicians or registered dietitians "
        "before making significant changes to their diet or lifestyle.\n"
        "- Keep responses supportive, concise, objective, and actionable."
    )

    if request.prediction_context:
        ctx = request.prediction_context
        top_probs = sorted(ctx.probabilities.items(), key=lambda x: -x[1])[:3]
        prob_str  = ", ".join(f"{c}: {p*100:.1f}%" for c, p in top_probs)

        metrics_section = "USER'S BODY METRICS & ASSESSED CLASSIFICATION:\n"
        if ctx.height is not None and ctx.weight is not None:
            bmi = round(ctx.weight / (ctx.height ** 2), 1)
            metrics_section += (
                f"- Height: {ctx.height} m\n"
                f"- Weight: {ctx.weight} kg\n"
                f"- Calculated BMI: {bmi}\n"
            )
        metrics_section += (
            f"- Predicted Obesity Category: {ctx.predicted_class}\n"
            f"- Model Confidence (top classes): {prob_str}\n"
            "Base your dietary and lifestyle advice specifically on these metrics and the predicted "
            "category. Reference them naturally without overwhelming the user. "
            "Always uphold the medical disclaimer."
        )
        system_instruction += f"\n\n{metrics_section}"

    if request.is_first_message:
        system_instruction += (
            "\n\nCRITICAL INSTRUCTION — FIRST MESSAGE ONLY:\n"
            "Your very first response MUST begin with this exact sentence, word-for-word, "
            "before any other content:\n"
            "\"Please note: I am an AI, not a doctor. These are general suggestions. "
            "You should consult with a healthcare professional before making significant "
            "changes to your diet or lifestyle.\"\n"
            "After this disclaimer, continue naturally with your tailored advice. "
            "Do NOT repeat this disclaimer verbatim in any subsequent messages."
        )

    contents: list[types.Content] = []
    for msg in request.messages:
        if msg.role == "system":
            continue  # System instructions are passed separately via GenerateContentConfig
        role = "model" if msg.role == "assistant" else msg.role
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg.content)],
            )
        )

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
            ),
        )
    except Exception as exc:
        logger.exception("Gemini API call failed")
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc

    reply_text = response.text.strip() if response.text else ""
    total_tokens = getattr(getattr(response, "usage_metadata", None), "total_token_count", None)

    return ChatResponse(
        reply=reply_text,
        model_used=GEMINI_MODEL,
        total_tokens=total_tokens,
    )
