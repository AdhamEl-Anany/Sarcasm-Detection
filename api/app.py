from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware

import torch
import gdown
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="ELECTRA Sarcasm Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "electra-small-sarcasm-final"
)

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1F-Kb8qt-VWqOB6xwgIqeN-rA4dQkeqPU"

tokenizer = None
model = None


@app.on_event("startup")
def load_model():
    global tokenizer, model

    try:
        MODEL_PATH.mkdir(parents=True, exist_ok=True)

        if not (MODEL_PATH / "config.json").exists():
            print("Downloading model from Google Drive...")
            gdown.download_folder(
                url=DRIVE_FOLDER_URL,
                output=str(MODEL_PATH),
                quiet=False,
                use_cookies=False
            )

        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_PATH)
        )
        model.eval()

        print("ELECTRA model loaded successfully!")

    except Exception as e:
        print(f"Model loading failed: {e}")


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
        predicted_class = int(
            torch.argmax(probabilities, dim=-1).item()
        )

    return {
        "text": request.text,
        "predicted_class": predicted_class,
        "label": model.config.id2label.get(
            predicted_class, str(predicted_class)
        ),
        "confidence": float(
            probabilities[0][predicted_class].item()
        )
    }
