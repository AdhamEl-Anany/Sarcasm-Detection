# Sarcasm Detection in News Headlines

**Basic of AI Skills: NLP Team Project (Detection track, idea #4)**

This project detects sarcasm in news headlines. It is a binary classification task: is a headline sarcastic or not?
We fine-tune several pretrained Hugging Face transformers on the same data split and compare them with a classical TF-IDF + Logistic Regression baseline.
The comparison covers F1 score, model size, and inference speed.
All fine-tuned models are served through a FastAPI backend and a real-time web front end, which is also online as a [live website](https://adhamel-anany.github.io/Sarcasm-Detection/).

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
├── notebooks/             # data & baseline, one notebook per model, comparison, explainability
├── models/                # saved baseline + download links for the fine-tuned models
├── docs/                  # figures used in this README
├── api/                   # FastAPI backend (app.py, Dockerfile)
├── hosted_api/            # lightweight ONNX API deployed on Vercel
├── frontend/              # real-time web client (index.html), published to GitHub Pages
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
| `08_Sarcasm_Comparison.ipynb` | Comparison of all models and the baseline: results table, F1 and size-vs-F1 plots, discussion of the best model and trade-offs |
| `09_Sarcasm_Explainability.ipynb` | LIME explanations for all models: per-headline word weights, a word-removal check, the words each model relies on, agreement between models, and headlines every model gets wrong |

---

## Fair comparison setup

Every transformer model uses the same:
- **Data:** the shared split in `data/`, with the `headline` column as input.
- **Tokenization:** `max_length=64` with dynamic padding. Headlines are about 10 words long, so nothing is cut off.
- **Training budget:** learning rate `2e-5`, 3 epochs, batch size 32, weight decay `0.01`, seed `42`.
- **Model selection:** the best epoch is chosen by validation F1.
- **Test set:** used only once, for the final evaluation.

The baseline's regularization strength `C` is tuned on the validation set. The best value is `C = 10`.

**Hyperparameters.** The baseline's `C` is tuned on the validation set. The transformers share one fixed training budget on purpose: giving each model its own learning rate or number of epochs would make the comparison measure the tuning effort instead of the model. The settings follow the usual fine-tuning recipe for these checkpoints (a small learning rate, 2e-5, and a few epochs), and the only choice made per model is the best of the 3 epochs, by validation F1.

---

## Results

All scores are on the **test set** (2,851 headlines). Precision, recall, and F1 are for the *sarcastic* class.

| Model | Accuracy | Precision | Recall | F1 | Params (M) | Size (MB) | Train time (s) | Inference (ms / headline) | CPU inference (ms / headline) ‡ |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | 0.7836 | 0.7739 | 0.7699 | 0.7719 | 0.02 | 0.7 | 3 | 0.05 | – |
| DistilBERT | 0.9256 | 0.9040 | 0.9440 | 0.9235 | 67.0 | 268.8 | 139 | 0.30 | 9.65 |
| BERT-base | 0.9302 | 0.9333 | 0.9189 | 0.9260 | 109.5 | 438.9 | 247 | 0.48 | 17.99 |
| RoBERTa-base | **0.9386** | 0.9610 | 0.9078 | **0.9336** | 124.6 | 503.4 | 260 | 0.52 | 20.68 |
| ALBERT-base-v2 | 0.9235 | 0.8968 | 0.9484 | 0.9219 | 11.7 | 49.0 | 197 | 0.83 | 24.34 |
| ELECTRA-small | 0.9071 | 0.8996 | 0.9056 | 0.9026 | 13.5 | 51.7 | 210 | 0.53 | 3.96 |
| DeBERTa-v3-small | 0.9302 | 0.9447 | 0.9063 | 0.9251 | 141.9 | 570.1 | 341 | 1.86 | 21.58 |

‡ All transformers timed the same way on the same CPU (4 threads, whole test set, batch 64, FP32 PyTorch), so this column compares every model fairly. ELECTRA-small INT8 takes 3.31 ms on the same setup.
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

### Explainability (LIME)

Notebook `09_Sarcasm_Explainability.ipynb` runs LIME on all seven models (the six transformers and the baseline) on the same test set. LIME removes words from a headline and watches how the predicted probability changes, so it shows which words pushed the model towards *Sarcastic* (green) or *Not sarcastic* (red).

**RoBERTa-base on 12 test headlines:** correct sarcastic, correct not sarcastic, missed sarcasm, and false alarms (one row each).

![LIME word weights for RoBERTa-base](docs/lime_roberta_examples.png)

**The words that matter most, per model** (mean LIME weight over the same 100 random test headlines):

![Mean LIME word weights per model](docs/lime_word_heatmap.png)

What the explanations show:
- **The models rely on the same signal words.** *nation* and *man* push towards *Sarcastic* in all seven models (typical of The Onion style, for example "nation's ..." and "man ..."), and *trump* pushes towards *Not sarcastic* in six of them.
- **The explanations can be trusted.** Deleting the top LIME word moved the probability in the direction LIME predicted in 10 to 12 of 12 headlines for every model.
- **The transformers agree with each other more than with the baseline.** The Spearman correlation of their word weights is 0.57–0.84 between transformers, and 0.41–0.68 with TF-IDF, which only sees content words without order.
- **Some headlines are hard for every model.** 46 of 2,851 test headlines (1.6 %) are wrong in all six transformers, often with no clear sarcastic word (for example "those we lost in 2011"). Their labels come from the source website, not from the text.
- **Error types differ.** RoBERTa misses sarcasm more often than it raises false alarms (135 vs 43); DistilBERT and ALBERT do the opposite (76 vs 136 and 70 vs 148).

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

## Live website

**Try it online: [https://adhamel-anany.github.io/Sarcasm-Detection/](https://adhamel-anany.github.io/Sarcasm-Detection/)**

The website is hosted on GitHub Pages. By default it calls the team API, which is hosted for free on Vercel at a fixed address:
**[https://sarcasm-detection-api.vercel.app](https://sarcasm-detection-api.vercel.app/docs)** (same endpoints as above: `/health`, `/models`, `POST /predict`).
The hosted API is [`hosted_api/app.py`](hosted_api/app.py). It runs the ONNX versions of the models below with onnxruntime instead of PyTorch, so it fits in a free serverless function. It does not depend on any team member's computer.
The first request after a quiet spell takes a few seconds; the first use of a model downloads it (2 to 7 s).

The page can also run the models **inside your browser** with [transformers.js](https://huggingface.co/docs/transformers.js) (it switches to this automatically if the API cannot be reached).
Each model was exported to ONNX, compressed, and uploaded to the Hugging Face Hub (links in [`models/README.md`](models/README.md)).
The first time you pick a model, the browser downloads it once and caches it. After that, predictions take a few milliseconds.

| ONNX model (API and browser) | Format | Download | Test F1 (ONNX) | Test F1 (PyTorch) |
|---|---|---|---|---|
| ELECTRA-small INT8 | dynamic INT8 | 14 MB | 0.898 | 0.900 |
| ELECTRA-small | FP32 | 54 MB | 0.903 | 0.903 |
| ALBERT-base-v2 | FP32 | 47 MB | 0.922 | 0.922 |
| DistilBERT | dynamic INT8 | 67 MB | 0.915 | 0.924 |
| BERT-base | dynamic INT8 | 110 MB | 0.921 | 0.926 |
| RoBERTa-base | dynamic INT8 | 125 MB | 0.935 | 0.934 |
| DeBERTa-v3-small | INT8 embeddings only | 273 MB | 0.923 | 0.925 |

All ONNX scores were measured on the full test set (2,851 headlines) with the exact files the website downloads.
Full INT8 quantization broke two models: ALBERT dropped to F1 0.852 (probably because its weights are shared across all 12 layers, so the same rounding error repeats in every layer) and DeBERTa-v3 to 0.883. ALBERT is therefore served in FP32 (it is small anyway), and for DeBERTa only the 128k-token embedding table is quantized, which keeps F1 at 0.923.

## Front end (real-time)

`frontend/index.html` is a single-file web client. It predicts **as you type** (300 ms after you stop typing) and shows:
- the label and a confidence bar,
- the latency of each prediction,
- the status (browser mode or API health),
- a table of recent predictions.

The **Runs on** selector chooses where the model runs:
- **FastAPI server:** the page calls `POST /predict` on the API. The model list comes from `GET /models`. This is the default: the live website uses the hosted API, and a page opened locally uses `http://127.0.0.1:8000`.
- **Your browser (no server):** the ONNX models above, run by transformers.js.

To use it with the API locally:
1. Start the API (see above).
2. Serve the page with `python -m http.server 8080` inside `frontend/`, then open `http://127.0.0.1:8080`.

More details are in [`frontend/README.md`](frontend/README.md).

### Known limitation

The models learned the style of *The Onion* headlines, not sarcasm in general.
A conversational sentence such as "what a nice day, i lost a chess game!" is classified as **not sarcastic** by all seven models, with high confidence.
Rewritten as a headline, "area man thrilled to lose chess game" is classified as **sarcastic** by all of them.
A high confidence score does not mean the prediction is correct: it only means the input looks like the training data of one class.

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
