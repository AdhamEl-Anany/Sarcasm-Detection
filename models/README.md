# Saved Models

The fine-tuned models are too large for GitHub, so each one is stored on Google Drive.
Every link below is shared as **"Anyone with the link"**, so it opens without signing in.

| # | Model | Notebook | Download link | Contents |
|---|---|---|---|---|
| 6 | ELECTRA-small | `06_Sarcasm_ELECTRA_small.ipynb` | [Google Drive](https://drive.google.com/drive/folders/1F-Kb8qt-VWqOB6xwgIqeN-rA4dQkeqPU?usp=sharing) | `model.safetensors`, `config.json`, tokenizer files, `electra-int8-state-dict.pt` (dynamic INT8 quantized weights) |

## Model details

### ELECTRA-small
- Base checkpoint: `google/electra-small-discriminator`
- Fine-tuning: 3 epochs, learning rate `2e-5`, batch size 32, `max_length=64`, seed 42
- Quantization: PyTorch dynamic INT8 on `nn.Linear` layers
- Metrics and the FP32 vs INT8 comparison are in `notebooks/06_Sarcasm_ELECTRA_small.ipynb`
- The FastAPI backend (`api/app.py`) downloads this folder automatically on first start.

## Adding a model

1. Copy the saved model folder (the `SAVE_DIR` from your notebook) to Google Drive.
2. Right-click the folder > Share > General access: **Anyone with the link**.
3. Add a row to the table above with the model name, notebook, link, and contents.

## Loading a downloaded model

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

path = "models/electra-small-sarcasm-final"   # the folder you downloaded
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()
```
