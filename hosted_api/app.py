"""Hosted version of the API (deployed on Vercel's free plan).

Same endpoints and responses as api/app.py, but it runs the ONNX versions of the models
(the ones the live website uses, hosted on Hugging Face) with onnxruntime instead of PyTorch,
so it is small enough for a free serverless function. ELECTRA INT8 (the default, 14 MB)
stays loaded; at most MAX_EXTRA_MODELS other models are kept in memory at a time.

Run locally:  uvicorn app:app --port 8000   (from this folder)
"""
import os
import shutil
import threading

# On a serverless host (Vercel) only /tmp is writable and nothing may run after a response,
# so model files go to /tmp and models are loaded inside the request instead of in the background.
SERVERLESS = bool(os.environ.get("VERCEL"))
if SERVERLESS:
    os.environ.setdefault("HF_HOME", "/tmp/hf")
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from tokenizers import Tokenizer

HF_USER = "Adham38981q"
MAX_LENGTH = 64  # same as training

# id -> (display name, Hugging Face repo, ONNX file). Test F1 is from the ONNX version.
MODELS = {
    "electra-small-int8": ("ELECTRA-small INT8 (F1 0.898)", "sarcasm-electra-small-onnx", "onnx/model_quantized.onnx"),
    "electra-small": ("ELECTRA-small (F1 0.903)", "sarcasm-electra-small-onnx", "onnx/model.onnx"),
    "roberta-base": ("RoBERTa-base INT8 (F1 0.935)", "sarcasm-roberta-base-onnx", "onnx/model_quantized.onnx"),
    "bert-base": ("BERT-base INT8 (F1 0.921)", "sarcasm-bert-base-onnx", "onnx/model_quantized.onnx"),
    "deberta-v3-small": ("DeBERTa-v3-small (F1 0.923)", "sarcasm-deberta-v3-small-onnx", "onnx/model_quantized.onnx"),
    "distilbert": ("DistilBERT INT8 (F1 0.915)", "sarcasm-distilbert-onnx", "onnx/model_quantized.onnx"),
    "albert-base-v2": ("ALBERT-base-v2 (F1 0.922)", "sarcasm-albert-base-v2-onnx", "onnx/model.onnx"),
}
# SKIP_MODELS drops models a small server can't hold (DeBERTa alone needs about 550 MB).
for skipped in filter(None, os.environ.get("SKIP_MODELS", "").split(",")):
    MODELS.pop(skipped.strip(), None)
DEFAULT_MODEL = "electra-small-int8"
MAX_EXTRA_MODELS = int(os.environ.get("MAX_EXTRA_MODELS", "2"))  # models kept besides the default

loaded = {}   # model id -> (tokenizer, session)
order = []    # non-default models, oldest first
errors = {}
loading = set()
lock = threading.Lock()
build_lock = threading.Lock()


def load_model(model_id):
    _, repo, onnx_file = MODELS[model_id]
    try:
        with build_lock:  # one at a time keeps peak memory low
            with lock:  # make room first
                while model_id != DEFAULT_MODEL and len(order) >= MAX_EXTRA_MODELS:
                    loaded.pop(order.pop(0), None)
            repo_id = f"{HF_USER}/{repo}"
            tokenizer = Tokenizer.from_file(hf_hub_download(repo_id, "tokenizer.json"))
            tokenizer.enable_truncation(MAX_LENGTH)
            tokenizer.no_padding()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            session = ort.InferenceSession(hf_hub_download(repo_id, onnx_file), options,
                                           providers=["CPUExecutionProvider"])
            if SERVERLESS:
                # /tmp is small (about 500 MB) and the model is now in memory, so free the disk.
                shutil.rmtree(os.environ["HF_HOME"], ignore_errors=True)
            with lock:
                loaded[model_id] = (tokenizer, session)
                if model_id != DEFAULT_MODEL:
                    order.append(model_id)
            errors.pop(model_id, None)
            print(f"{model_id} loaded.", flush=True)
    except Exception as e:
        errors[model_id] = str(e)
        print(f"Loading {model_id} failed: {e}", flush=True)
    finally:
        with lock:
            loading.discard(model_id)


def start_loading(model_id):
    with lock:
        if model_id in loaded or model_id in loading:
            return
        loading.add(model_id)
    if SERVERLESS:
        load_model(model_id)  # finishes before the response is sent
    else:
        threading.Thread(target=load_model, args=(model_id,), daemon=True).start()


@asynccontextmanager
async def lifespan(app):
    start_loading(DEFAULT_MODEL)
    yield


app = FastAPI(title="Sarcasm Detection API (ONNX)", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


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


@app.get("/")
def root():
    return {"message": "Sarcasm Detection API. See /docs, /health, /models and POST /predict."}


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
        "models": [{"id": k, "name": v[0], "status": status(k)} for k, v in MODELS.items()],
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

    entry = loaded.get(model_id)
    if entry is None and SERVERLESS:
        start_loading(model_id)
        entry = loaded.get(model_id)
    if entry is None:
        if model_id in errors and model_id not in loading:
            error = errors[model_id]
            start_loading(model_id)
            raise HTTPException(status_code=503, detail=f"Model '{model_id}' failed to load ({error}). Retrying.")
        start_loading(model_id)
        raise HTTPException(status_code=503,
                            detail=f"Model '{model_id}' is loading (first use downloads it). Try again in a moment.")

    tokenizer, session = entry
    enc = tokenizer.encode(text)
    feeds = {}
    for inp in session.get_inputs():
        if inp.name == "input_ids":
            feeds[inp.name] = np.array([enc.ids], dtype=np.int64)
        elif inp.name == "attention_mask":
            feeds[inp.name] = np.array([enc.attention_mask], dtype=np.int64)
        elif inp.name == "token_type_ids":
            feeds[inp.name] = np.array([enc.type_ids], dtype=np.int64)
    logits = session.run(None, feeds)[0][0]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    predicted_class = int(probabilities.argmax())

    return {
        "text": request.text,
        "model": model_id,
        "predicted_class": predicted_class,
        "label": "Sarcastic" if predicted_class == 1 else "Not sarcastic",
        "confidence": float(probabilities[predicted_class]),
    }
