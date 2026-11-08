# Serving image for the chat app. Training runs on your machine, not in this image.
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py .
COPY model/ model/
COPY tokenizer/ tokenizer/
COPY serve/ serve/
COPY artifacts/tokenizer/ artifacts/tokenizer/

EXPOSE 8000
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
