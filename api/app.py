import os
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="ELECTRA Sarcasm Detection API")

# Model location
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "electra-small-sarcasm-final"
)

tokenizer = None
model = None


@app.on_event("startup")
def load_model():
    global tokenizer, model

    if not MODEL_PATH.exists():
        print(f"Model folder not found: {MODEL_PATH}")
        return

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )
    model.eval()

    print("ELECTRA model loaded successfully!")


class PredictionRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {
        "status": "running",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)
        predicted_class = int(torch.argmax(probabilities, dim=-1).item())

    return {
        "text": request.text,
        "predicted_class": predicted_class,
        "label": model.config.id2label.get(
            predicted_class, str(predicted_class)
        ),
        "confidence": float(probabilities[0][predicted_class].item())
    }
