FROM python:3.12.7-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY inference_core.py .
COPY least_squares_core.py .
COPY static ./static

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
