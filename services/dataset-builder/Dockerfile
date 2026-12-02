FROM python:3.12.7-slim

WORKDIR /app
COPY services/dataset-builder/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY services/dataset-builder/dataset_core.py .
COPY services/dataset-builder/dataset_builder.py .
COPY services/sensor-simulator/simulation.py .

ENTRYPOINT ["python", "-u", "dataset_builder.py"]

