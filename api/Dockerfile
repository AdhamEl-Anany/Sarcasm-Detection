# Container for the hosted API (Hugging Face Spaces, Docker SDK).
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user app.py .
USER user

ENV MODELS_DIR=/home/user/models \
    PRELOAD_MODELS=all \
    HF_HOME=/home/user/.cache/huggingface

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
