FROM python:3.12.7-slim

WORKDIR /app

COPY services/model-trainer/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY services/model-trainer/model_metrics.py .
COPY services/model-trainer/train_models.py .

ENTRYPOINT ["python", "-u", "train_models.py"]
