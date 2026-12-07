# Sarcasm Detection in News Headlines

**Basic of AI Skills: NLP Team Project (Detection track, idea #4)**

This project detects sarcasm in news headlines. It is a binary classification task: is a headline sarcastic or not?
We fine-tune several pretrained Hugging Face transformers on the same data split and compare them with a classical TF-IDF + Logistic Regression baseline.
The comparison covers F1 score, model size, and inference speed.
All fine-tuned models are served through a FastAPI backend and a real-time web front end.

---

## Dataset

| | |
|---|---|
| **Source** | News Headlines Dataset for Sarcasm Detection (Misra & Arora), loaded from Hugging Face as [`raquiba/Sarcasm_News_Headline`](https://huggingface.co/datasets/raquiba/Sarcasm_News_Headline) |
| **Content** | Headlines from *The Onion* (sarcastic, label `1`) and *HuffPost* (not sarcastic, label `0`) |
| **After cleaning** | 28,503 unique headlines (duplicates and empty rows removed) |
| **Split** | Stratified 80 / 10 / 10 with `random_state=42` |

| Split | File | Headlines | Not sarcastic | Sarcastic |
|---|---|---|---|---|
| Train | `data/train.csv` | 22,802 | 11,961 | 10,841 |
| Validation | `data/val.csv` | 2,850 | 1,495 | 1,355 |
| Test | `data/test.csv` | 2,851 | 1,495 | 1,356 |

Each CSV file has three columns:
- `headline`: the cleaned headline text. All transformer models use this column.
- `clean`: the headline with stopwords removed. Only the TF-IDF baseline uses this column.
- `label`: `1` for sarcastic, `0` for not sarcastic.

Stopwords are kept for the transformers because words like *not*, *why* or *just* often carry the sarcasm.

---

## Repository structure

```
Sarcasm-Detection/
├── data/                  # shared train / val / test split (CSV)
├── notebooks/             # one notebook per model + shared data & baseline notebook
├── models/                # saved baseline + download links for the fine-tuned models
├── docs/                  # figures used in this README
├── api/                   # FastAPI backend (app.py)
├── frontend/              # real-time web client (index.html)
└── requirements.txt       # all Python dependencies
```

| Notebook | Content |
|---|---|
| `01_Sarcasm_Data_and_Baseline.ipynb` | Exploratory analysis, preprocessing, the shared split, TF-IDF + Logistic Regression baseline |
| `02_Sarcasm_DistilBERT.ipynb` | DistilBERT fine-tuning and evaluation |
| `03_Sarcasm_BERT.ipynb` | BERT-base fine-tuning and evaluation |
| `04_Sarcasm_RoBERTa.ipynb` | RoBERTa-base fine-tuning and evaluation |
| `05_Sarcasm_ALBERT.ipynb` | ALBERT-base-v2 fine-tuning and evaluation |
| `06_Sarcasm_ELECTRA_small.ipynb` | ELECTRA-small fine-tuning, evaluation, and dynamic INT8 quantization |
| `07_Sarcasm_DeBERTa_v3_small.ipynb` | DeBERTa-v3-small fine-tuning and evaluation |

---

## Fair comparison setup

Every transformer model uses the same:
- **Data:** the shared split in `data/`, with the `headline` column as input.
- **Tokenization:** `max_length=64` with dynamic padding. Headlines are about 10 words long, so nothing is cut off.
- **Training budget:** learning rate `2e-5`, 3 epochs, batch size 32, weight decay `0.01`, seed `42`.
- **Model selection:** the best epoch is chosen by validation F1.
- **Test set:** used only once, for the final evaluation.

The baseline's regularization strength `C` is tuned on the validation set. The best value is `C = 10`.

---

## Results

All scores are on the **test set** (2,851 headlines). Precision, recall, and F1 are for the *sarcastic* class.

| Model | Accuracy | Precision | Recall | F1 | Params (M) | Size (MB) | Train time (s) | Inference (ms / headline) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | 0.7836 | 0.7739 | 0.7699 | 0.7719 | 0.02 | 0.7 | 3 | 0.05 |
| DistilBERT | 0.9256 | 0.9040 | 0.9440 | 0.9235 | 67.0 | 268.8 | 139 | 0.30 |
| BERT-base | 0.9302 | 0.9333 | 0.9189 | 0.9260 | 109.5 | 438.9 | 247 | 0.48 |
| RoBERTa-base | **0.9386** | 0.9610 | 0.9078 | **0.9336** | 124.6 | 503.4 | 260 | 0.52 |
| ALBERT-base-v2 | 0.9235 | 0.8968 | 0.9484 | 0.9219 | 11.7 | 49.0 | 197 | 0.83 |
| ELECTRA-small | 0.9071 | 0.8996 | 0.9056 | 0.9026 | – | 51.7 | – | 6.69 † |
| DeBERTa-v3-small | 0.9302 | 0.9447 | 0.9063 | 0.9251 | 141.9 | 570.1 | 341 | 1.86 |

† ELECTRA's inference time was measured on **CPU**. All other transformers were timed on a T4 GPU, so this number is not directly comparable.
"–" means the value is not reported in that model's notebook.

![Test F1 and model size per model](docs/model_comparison.png)

### Discussion

- **All transformers beat the baseline by a wide margin.** F1 rises from 0.772 to 0.90–0.93, a gain of about 13–16 points. The baseline only sees word counts. The transformers capture word order and context, which sarcasm depends on.
- **Best accuracy: RoBERTa-base** (F1 0.934, accuracy 0.939). It was pretrained on far more text than BERT, including news and web data, which suits headlines. It is also the most precise model (0.961): when it says "sarcastic", it is almost always right.
- **The next four are within 0.5 F1 points of each other.** BERT-base, DeBERTa-v3-small, DistilBERT, and ALBERT score between 0.922 and 0.926. At this level, the differences are about the size of run-to-run noise.
- **Size:** DeBERTa-v3-small is the largest model on disk (570 MB). Most of its size comes from its 128k-token vocabulary.
- **Best trade-off: ALBERT-base-v2.** It reaches F1 0.922 at only 49 MB, about 10× smaller than RoBERTa. This comes from cross-layer parameter sharing.
- **Precision vs recall:** DistilBERT and ALBERT lean toward recall (they catch more sarcastic headlines). RoBERTa, DeBERTa, and BERT lean toward precision (fewer false alarms).

### Quantization (ELECTRA-small)

PyTorch dynamic INT8 quantization of the `nn.Linear` layers, measured on CPU:

| Version | Accuracy | F1 | Weights (MB) | CPU inference (ms / headline) |
|---|---|---|---|---|
| FP32 | 0.9071 | 0.9026 | 51.71 | 6.69 |
| Dynamic INT8 | 0.9046 | 0.9001 | 24.54 | 6.36 |

Quantization halves the model size (−53 %) and costs only 0.25 F1 points. The speedup on CPU is small (about 5 %).

---

## Setup

### Requirements

- Python 3.10+
- A GPU is recommended for training. All notebooks run on Google Colab with a T4 GPU.

All dependencies (notebooks, saved baseline, API) are listed in [`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

In Colab you don't need this: each notebook installs what it needs in its first cell.

### Run the notebooks

1. Open a notebook from `notebooks/` in Google Colab.
2. Choose Runtime > Change runtime type > **T4 GPU**.
3. Choose Runtime > **Run all**.

Each notebook clones this repository to get the shared `data/` split. It then trains, evaluates on the test set, and saves its model. Training takes about 3–10 minutes per model on a T4.

### Saved models

The baseline is saved in this repository: `models/tfidf-logreg-sarcasm.joblib`.
The fine-tuned transformers are too large for GitHub, so they are on Google Drive.
Download links and loading instructions are in [`models/README.md`](models/README.md).

---

## API (FastAPI)

The backend serves **every fine-tuned model of the team**. The client picks one with the `model` field.

```bash
cd api
pip install -r requirements.txt
uvicorn app:app --reload
```

- At startup the API loads the default model, **ELECTRA-small** (small and fast).
- The other models are downloaded from Google Drive the first time they are requested, then kept in memory. While a model is downloading, `/predict` answers `503` with a "loading" message. Try again a moment later.
- `electra-small-int8` is the dynamic INT8 version of ELECTRA from the quantization step.

| Endpoint | Description |
|---|---|
| `GET /health` | Service status, whether the default model is loaded, and which models are in memory |
| `GET /models` | All available models, the default, and each model's status (`loaded`, `loading`, `not_loaded`, `error`) |
| `POST /predict` | Body `{"text": "...", "model": "roberta-base"}` (`model` is optional). Returns the model used, the label, the predicted class, and the confidence. |

Model ids: `electra-small`, `electra-small-int8`, `roberta-base`, `bert-base`, `deberta-v3-small`, `distilbert`, `albert-base-v2`.

Swagger UI is at **http://127.0.0.1:8000/docs**, where you can test every endpoint.

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json"      -d '{"text": "area man passionate defender of what he imagines constitution to be", "model": "bert-base"}'
```

---

## Front end (real-time)

`frontend/index.html` is a single-file web client. It sends the headline to the API **as you type** (300 ms after you stop typing) and shows:
- the label and a confidence bar,
- the latency of each request,
- the API status,
- a table of recent predictions.

A drop-down lets you pick the model, using the list from `GET /models`.

1. Start the API (see above).
2. Open `frontend/index.html` in a browser, or serve it with `python -m http.server 8080` inside `frontend/`.

A **Demo mode** checkbox lets you try the interface without the backend. Its results are fake.
More details are in [`frontend/README.md`](frontend/README.md).

---

## Team

| # | Member (GitHub) | Model | Additional role |
|---|---|---|---|
| 1 | [@mariammohammed12395](https://github.com/mariammohammed12395) | DistilBERT | Data & preprocessing |
| 2 | [@toqaaashraf62-star](https://github.com/toqaaashraf62-star) | BERT-base | Baseline model |
| 3 | [@Maria-Victor](https://github.com/Maria-Victor) | RoBERTa | Evaluation & comparison |
| 4 | [@venomaigo230-boop](https://github.com/venomaigo230-boop) | ALBERT | Explainability |
| 5 | [@YMo-svg](https://github.com/YMo-svg) | ELECTRA-small | FastAPI & quantization |
| 6 | [@AdhamEl-Anany](https://github.com/AdhamEl-Anany) | DeBERTa-v3-small | Front end & real-time |
