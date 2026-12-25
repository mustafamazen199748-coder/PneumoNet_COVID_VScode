# صورة بايثون خفيفة
FROM python:3.12-slim

# مجلد العمل داخل الحاوية
WORKDIR /app

# نثبت المكتبات أولاً حتى لا يعاد تثبيتها عند كل تعديل في الكود
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# نسخ الكود والنموذج فقط إلى داخل الصورة
COPY predict_covid_classifier_convnext_tiny.py final_model.onnx ./

EXPOSE 8000

# تشغيل الـ API
CMD ["uvicorn", "predict_covid_classifier_convnext_tiny:app", "--host", "0.0.0.0", "--port", "8000"]
