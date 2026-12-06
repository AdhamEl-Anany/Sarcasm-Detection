# Front end: live sarcasm detector

A single-file web client (`index.html`, plain HTML + JavaScript, no build step) that calls the team's FastAPI backend.

Features:
- **Real-time:** the headline is sent to the API 300 ms after you stop typing. The result updates without pressing a button.
- Label with a confidence bar, request latency, and a table of recent predictions.
- API status indicator, refreshed every 10 s from `GET /health`.
- Model selector. It sends a `model` field with each request and fills its list from `GET /models` when the API offers it.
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

## Backend requirements

The browser blocks calls from the page to the API unless CORS is enabled. `api/app.py` needs:

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
```

API contract used by the page:

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | – | `{"status": "running", "model_loaded": true}` |
| `POST /predict` | `{"text": "...", "model": "electra-small"}` (`model` is optional) | `{"label": "Sarcastic", "predicted_class": 1, "confidence": 0.97}` |
| `GET /models` (optional) | – | `{"models": ["electra-small", "bert-base", ...], "default": "electra-small"}` |

If `/models` doesn't exist, the page shows one "Default model" option and doesn't send `model`.
