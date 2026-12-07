import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import gdown
import requests
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Where downloaded models are stored (repo's models/ folder by default; set MODELS_DIR on a server).
MODELS_DIR = Path(os.environ.get("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))
DRIVE_FILE_URL = "https://drive.usercontent.google.com/download"
MAX_LENGTH = 64  # same as training

# Every fine-tuned model of the team. Each one is a folder in the shared Drive folder
# (see models/README.md). Test F1 comes from each model's notebook.
MODELS = {
    "electra-small": {"name": "ELECTRA-small (F1 0.903)", "folder": "electra-small-sarcasm-final",
                      "drive_id": "1F-Kb8qt-VWqOB6xwgIqeN-rA4dQkeqPU"},
    "electra-small-int8": {"name": "ELECTRA-small INT8 quantized (F1 0.900)", "folder": "electra-small-sarcasm-final",
                           "drive_id": "1F-Kb8qt-VWqOB6xwgIqeN-rA4dQkeqPU", "int8": "electra-int8-state-dict.pt"},
    "roberta-base": {"name": "RoBERTa-base (F1 0.934)", "folder": "roberta-sarcasm-final",
                     "drive_id": "1Pjs3ChNW5Gx0eymaA5wfTwHioLYZkx65"},
    "bert-base": {"name": "BERT-base (F1 0.926)", "folder": "bert-sarcasm-final",
                  "drive_id": "128AMtvJ9iBvdt02Emh6ivkILCf5b3Nox"},
    "deberta-v3-small": {"name": "DeBERTa-v3-small (F1 0.925)", "folder": "deberta-v3-small-sarcasm-final",
                         "drive_id": "1yrc5K1e4wDHAJKxJ2j0xNoFDa7_i_9-M"},
    "distilbert": {"name": "DistilBERT (F1 0.924)", "folder": "distilbert-sarcasm-final",
                   "drive_id": "1faQpx1x2eROR4SIjP1rZaB4V70kqPID9"},
    "albert-base-v2": {"name": "ALBERT-base-v2 (F1 0.922)", "folder": "albert-base-v2-sarcasm-final",
                       "drive_id": "1CNteiUVs7ZGoCp__byuFo8_wuZxTulLJ"},
}
DEFAULT_MODEL = "electra-small"  # small and fast; loaded at startup

loaded = {}   # model id -> (tokenizer, model)
errors = {}   # model id -> last loading error
loading = set()
lock = threading.Lock()
build_lock = threading.Lock()


def download_file(file_id, dest):
    """Download one public Drive file (confirm=t skips the virus-scan page of large files)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(DRIVE_FILE_URL, params={"id": file_id, "export": "download", "confirm": "t"},
                      stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.replace(dest)


def download(cfg):
    path = MODELS_DIR / cfg["folder"]
    if not (path / "config.json").exists():
        print(f"Downloading {cfg['folder']} from Google Drive...")
        path.mkdir(parents=True, exist_ok=True)
        # gdown only lists the folder; the files are fetched directly, config.json last,
        # so a half-finished download is never mistaken for a complete one.
        files = gdown.download_folder(id=cfg["drive_id"], output=str(path), skip_download=True,
                                      quiet=True, use_cookies=False) or []
        files.sort(key=lambda f: f.path == "config.json")
        for f in files:
            print(f"  {cfg['folder']}/{f.path}")
            download_file(f.id, path / f.path)
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"no model files found in the Drive folder of {cfg['folder']}")
    return path


def load_model(model_id):
    """Download (first time only) and load one model. Runs in a background thread."""
    cfg = MODELS[model_id]
    try:
        path = download(cfg)
        # from_pretrained is not thread-safe: two models loading at once can end up
        # with empty ("meta") weights, so models are built one at a time.
        with build_lock:
            tokenizer = AutoTokenizer.from_pretrained(str(path))
            model = AutoModelForSequenceClassification.from_pretrained(str(path)).eval()
            if cfg.get("int8"):
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                model.load_state_dict(torch.load(path / cfg["int8"], map_location="cpu", weights_only=False))
        loaded[model_id] = (tokenizer, model)
        errors.pop(model_id, None)
        print(f"{model_id} loaded.")
    except Exception as e:
        errors[model_id] = str(e)
        print(f"Loading {model_id} failed: {e}")
    finally:
        with lock:
            loading.discard(model_id)


def start_loading(model_id):
    with lock:
        if model_id in loaded or model_id in loading:
            return
        loading.add(model_id)
    threading.Thread(target=load_model, args=(model_id,), daemon=True).start()


@asynccontextmanager
async def lifespan(app):
    start_loading(DEFAULT_MODEL)
    # PRELOAD_MODELS=all (used on the hosted demo) loads every model in the background at startup,
    # so users never wait for a download.
    if os.environ.get("PRELOAD_MODELS") == "all":
        threading.Thread(target=preload_all, daemon=True).start()
    yield


def preload_all():
    for model_id in MODELS:
        if model_id not in loaded:
            load_model_sync(model_id)


def load_model_sync(model_id):
    with lock:
        if model_id in loaded or model_id in loading:
            return
        loading.add(model_id)
    load_model(model_id)


app = FastAPI(title="Sarcasm Detection API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def status(model_id):
    if model_id in loaded:
        return "loaded"
    if model_id in loading:
        return "loading"
    if model_id in errors:
        return "error"
    return "not_loaded"


class PredictionRequest(BaseModel):
    text: str
    model: Optional[str] = None


@app.get("/health")
def health():
    return {
        "status": "running",
        "model_loaded": DEFAULT_MODEL in loaded,
        "default_model": DEFAULT_MODEL,
        "loaded_models": list(loaded),
    }


@app.get("/models")
def list_models():
    return {
        "default": DEFAULT_MODEL,
        "models": [{"id": k, "name": v["name"], "status": status(k)} for k, v in MODELS.items()],
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    model_id = request.model or DEFAULT_MODEL
    if model_id not in MODELS:
        raise HTTPException(status_code=400,
                            detail=f"Unknown model '{model_id}'. Choose one of: {', '.join(MODELS)}")

    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if model_id not in loaded:
        if model_id in errors and model_id not in loading:
            error = errors[model_id]
            start_loading(model_id)  # retry on the next request
            raise HTTPException(status_code=503, detail=f"Model '{model_id}' failed to load ({error}). Retrying.")
        start_loading(model_id)  # first request for this model: download and load it in the background
        raise HTTPException(status_code=503,
                            detail=f"Model '{model_id}' is loading (first use downloads it). Try again in a moment.")

    tokenizer, model = loaded[model_id]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.no_grad():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
    predicted_class = int(torch.argmax(probabilities).item())

    return {
        "text": request.text,
        "model": model_id,
        "predicted_class": predicted_class,
        "label": "Sarcastic" if predicted_class == 1 else "Not sarcastic",
        "confidence": float(probabilities[predicted_class].item()),
    }
