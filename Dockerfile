FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The model changes rarely, so it gets its own cached layer before the code
COPY final_model.onnx .
COPY predict_covid_classifier_convnext_tiny.py .

# Run as a non-root user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "predict_covid_classifier_convnext_tiny:app", "--host", "0.0.0.0", "--port", "8000"]
