# Saved Models

The fine-tuned models are too large for GitHub, so they are stored on Google Drive.
All links are shared as **"Anyone with the link"**, so they open without signing in.

**Shared models folder:** [Sarcasm-Detection models on Google Drive](https://drive.google.com/drive/folders/1f5KaA8kvWGcQNAAODlDtHbuNbxy4eACz?usp=sharing)

| # | Model | Notebook | Download link | Folder on Drive |
|---|---|---|---|---|
| 0 | TF-IDF + Logistic Regression (baseline) | `01_Sarcasm_Data_and_Baseline.ipynb` | In this repo: [`tfidf-logreg-sarcasm.joblib`](tfidf-logreg-sarcasm.joblib) (0.7 MB) | – |
| 2 | DistilBERT | `02_Sarcasm_DistilBERT.ipynb` | [Shared models folder](https://drive.google.com/drive/folders/1f5KaA8kvWGcQNAAODlDtHbuNbxy4eACz?usp=sharing) | `distilbert-sarcasm-final` |
| 3 | BERT-base | `03_Sarcasm_BERT.ipynb` | [Shared models folder](https://drive.google.com/drive/folders/1f5KaA8kvWGcQNAAODlDtHbuNbxy4eACz?usp=sharing) | `bert-sarcasm-final` |
| 4 | RoBERTa-base | `04_Sarcasm_RoBERTa.ipynb` | [Shared models folder](https://drive.google.com/drive/folders/1f5KaA8kvWGcQNAAODlDtHbuNbxy4eACz?usp=sharing) | `roberta-sarcasm-final` |
| 5 | ALBERT | `05_Sarcasm_ALBERT.ipynb` | [Shared models folder](https://drive.google.com/drive/folders/1f5KaA8kvWGcQNAAODlDtHbuNbxy4eACz?usp=sharing) | `albert-base-v2-sarcasm-final` |
| 6 | ELECTRA-small | `06_Sarcasm_ELECTRA_small.ipynb` | [Shared models folder](https://drive.google.com/drive/folders/1f5KaA8kvWGcQNAAODlDtHbuNbxy4eACz?usp=sharing) · [original ELECTRA folder](https://drive.google.com/drive/folders/1F-Kb8qt-VWqOB6xwgIqeN-rA4dQkeqPU?usp=sharing) | `electra-small-sarcasm-final` (the original folder also has `electra-int8-state-dict.pt`, the dynamic INT8 weights) |
| 7 | DeBERTa-v3-small | `07_Sarcasm_DeBERTa_v3_small.ipynb` | [Shared models folder](https://drive.google.com/drive/folders/1f5KaA8kvWGcQNAAODlDtHbuNbxy4eACz?usp=sharing) | `deberta-v3-small-sarcasm-final` |

Each model folder contains `model.safetensors`, `config.json`, and the tokenizer files, saved with `trainer.save_model()` and `tokenizer.save_pretrained()`.

## Training setup (same for every model)

- Shared split: `data/train.csv`, `data/val.csv`, `data/test.csv`
- Input text: `headline` column, `max_length=64`
- Learning rate `2e-5`, 3 epochs, batch size 32, weight decay `0.01`, seed 42
- Best epoch selected by validation F1; the test set is used once for the final evaluation

### ELECTRA-small quantization
- PyTorch dynamic INT8 quantization of the `nn.Linear` layers
- The FP32 vs INT8 comparison (size, speed, accuracy) is in `notebooks/06_Sarcasm_ELECTRA_small.ipynb`
- The FastAPI backend (`api/app.py`) can serve both the FP32 model (`electra-small`) and the INT8 model (`electra-small-int8`).

## ONNX versions (used by the live website)

The website runs the models in the browser. Each model was exported to ONNX with Hugging Face Optimum and uploaded to the Hugging Face Hub:

| Model | Hugging Face repo | File used | Test F1 |
|---|---|---|---|
| ELECTRA-small | [sarcasm-electra-small-onnx](https://huggingface.co/Adham38981q/sarcasm-electra-small-onnx) | `onnx/model.onnx` (FP32) and `onnx/model_quantized.onnx` (INT8) | 0.903 / 0.898 |
| RoBERTa-base | [sarcasm-roberta-base-onnx](https://huggingface.co/Adham38981q/sarcasm-roberta-base-onnx) | `onnx/model_quantized.onnx` (INT8) | 0.935 |
| BERT-base | [sarcasm-bert-base-onnx](https://huggingface.co/Adham38981q/sarcasm-bert-base-onnx) | `onnx/model_quantized.onnx` (INT8) | 0.921 |
| DeBERTa-v3-small | [sarcasm-deberta-v3-small-onnx](https://huggingface.co/Adham38981q/sarcasm-deberta-v3-small-onnx) | `onnx/model_quantized.onnx` (INT8 embeddings only) | 0.923 |
| DistilBERT | [sarcasm-distilbert-onnx](https://huggingface.co/Adham38981q/sarcasm-distilbert-onnx) | `onnx/model_quantized.onnx` (INT8) | 0.915 |
| ALBERT-base-v2 | [sarcasm-albert-base-v2-onnx](https://huggingface.co/Adham38981q/sarcasm-albert-base-v2-onnx) | `onnx/model.onnx` (FP32) | 0.922 |

The F1 scores are measured on the test set with these exact files. The comparison with PyTorch is in the main README.

## Used by the API

`api/app.py` downloads each model from the folders above the first time it is requested, into this `models/` folder.

## How to use the baseline

The baseline is a scikit-learn pipeline (TF-IDF + Logistic Regression, `C=10`) saved with `joblib` and scikit-learn 1.9. It expects the stopword-free `clean` text:

```python
import joblib
baseline = joblib.load("models/tfidf-logreg-sarcasm.joblib")
baseline.predict(["area man passionate defender imagines constitution"])   # 1 = sarcastic
```

## How to use a downloaded model

1. Open the Drive link and download the model folder (Drive gives you a `.zip`).
2. Unzip it into this `models/` folder, e.g. `models/bert-sarcasm-final/`.
3. Load it:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

path = "models/bert-sarcasm-final"   # the folder you downloaded
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()
```
