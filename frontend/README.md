# Front end: live sarcasm detector

A single-file web client (`index.html`, plain HTML + JavaScript, no build step).

**Live version:** https://adhamel-anany.github.io/Sarcasm-Detection/ (GitHub Pages serves the `gh-pages` branch, which holds a copy of this folder. To publish changes: `git subtree push --prefix frontend origin gh-pages`).

The page can run the models in two ways (the **Runs on** selector):
- **Your browser (no server):** transformers.js downloads the ONNX models from the Hugging Face Hub, caches them, and runs them locally. Default on the live website.
- **FastAPI server:** the page calls the team's API. Default when the page is opened locally.

To use the API from a phone or another computer, expose it with a [Cloudflare quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/):

```
cloudflared tunnel --url http://127.0.0.1:8000
```

Then add the printed address to the live site's link, for example
`https://adhamel-anany.github.io/Sarcasm-Detection/?api=https://example.trycloudflare.com`.
The page switches to "FastAPI server" with that address. The tunnel works only while the computer and the API are running, and its address changes every time it starts.

Features:
- **Real-time:** the headline is sent to the API 300 ms after you stop typing. The result updates without pressing a button.
- Label with a confidence bar, request latency, and a table of recent predictions.
- API status indicator, refreshed every 10 s from `GET /health`.
- Model selector, filled from `GET /models`. Every fine-tuned model of the team can be picked. If a model is still downloading on the API side, the page retries automatically.
- Clear error messages for an empty or invalid input, a model that isn't loaded, or an API that is offline.
- **Demo mode** (checkbox): gives fake results so you can try the UI without the backend. A "DEMO MODE" badge shows while it is on.

## How to run

1. Start the API (from the repository root):
   ```bash
   cd api
   pip install -r requirements.txt
   uvicorn app:app --reload
   ```
   The API runs at `http://127.0.0.1:8000`. Swagger UI is at `http://127.0.0.1:8000/docs`.

2. Open the front end. Either double-click `frontend/index.html`, or serve it:
   ```bash
   cd frontend
   python -m http.server 8080
   ```
   Then open `http://127.0.0.1:8080`.

3. If the API runs on another host or port, change the **API URL** field. The page remembers it.

## API contract used by the page

CORS is already enabled in `api/app.py`, so the page can call the API from any address.

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | – | `{"status": "running", "model_loaded": true, "default_model": "electra-small", "loaded_models": [...]}` |
| `GET /models` | – | `{"default": "electra-small", "models": [{"id": "roberta-base", "name": "RoBERTa-base (F1 0.934)", "status": "loaded"}, ...]}` |
| `POST /predict` | `{"text": "...", "model": "roberta-base"}` (`model` is optional) | `{"model": "roberta-base", "label": "Sarcastic", "predicted_class": 1, "confidence": 0.97}` |

If `/models` doesn't exist (older API), the page shows one "Default model" option and doesn't send `model`.
