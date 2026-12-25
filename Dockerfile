
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY predict_covid_classifier_convnext_tiny.py final_model.onnx ./

EXPOSE 8000

CMD ["uvicorn", "predict_covid_classifier_convnext_tiny:app", "--host", "0.0.0.0", "--port", "8000"]
