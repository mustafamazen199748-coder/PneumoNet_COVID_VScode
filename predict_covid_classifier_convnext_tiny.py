# -*- coding: utf-8 -*-
"""COVID / Normal classifier (ConvNeXt-Tiny, ONNX) served with FastAPI."""

# %% Part One: Processing and Model Invocation

import io
import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

ONNX_PATH = os.getenv("ONNX_PATH", "final_model.onnx")
CLASSES = ["COVID", "Normal"]          # COVID = 0 and Normal = 1
MAX_FILE_BYTES = 20 * 1024 * 1024      # Reject uploads larger than 20 MB
MIN_IMAGE_SIDE = 224                   # Reject images smaller than the model input

# The model is copied into the Docker image, so there is no upload step
if not os.path.exists(ONNX_PATH):
    raise FileNotFoundError(f"Model file not found: {ONNX_PATH}")
print(f"Model size: {os.path.getsize(ONNX_PATH) / 1e6:.0f} MB")

# ----- Load the model -----
session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
print("input :", input_name, session.get_inputs()[0].shape)
print("output :", output_name, session.get_outputs()[0].shape)

# Ensuring the model matches the settings: 224×224 input and an output with a number of classes equal to the number of categories
assert list(session.get_inputs()[0].shape[1:]) == [3, 224, 224], "The input size does not match the processing."
assert session.get_outputs()[0].shape[-1] == len(CLASSES), "The number of outputs does not match CLASSES"


# ----- Preprocessing (matches val_transforms used during training) -----
def preprocess_pytorch_style(X, resize_size=236, crop_size=224):
    """
    X: Shape (N, H, W, 3) with values in [0, 255] (e.g., (1, 299, 299, 3))
    Output: Shape (N, 3, 224, 224), type float32

    Steps: Resize the shorter side to 236 (using bilinear interpolation), followed by a CenterCrop to 224.
    Then, divide by 255, convert from NHWC to NCHW format, and apply ImageNet normalization.
    """
    batch = []
    for img in X:
        # Resizing is performed using PIL, exactly as in the training phase (with antialiasing)
        pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        w, h = pil.size
        if w <= h:
            new_w, new_h = resize_size, int(resize_size * h / w)
        else:
            new_w, new_h = int(resize_size * w / h), resize_size
        pil = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)

        # Cutting from the middle
        left = int(round((new_w - crop_size) / 2.0))
        top = int(round((new_h - crop_size) / 2.0))
        pil = pil.crop((left, top, left + crop_size, top + crop_size))
        batch.append(np.asarray(pil, dtype=np.float32))

    X = np.stack(batch) / 255.0

    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

    # Convert NHWC -> NCHW
    X = X.transpose(0, 3, 1, 2)

    # Normalize
    X = (X - mean) / std

    return X.astype(np.float32)


# ----- Prediction Function -----
def softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))   # Subtract the max for numerical stability
    return exp / exp.sum(axis=1, keepdims=True)


def predict(image_path):
    image = Image.open(image_path)
    # 16-bit images are clipped to white by convert("RGB"), which silently corrupts the prediction
    if image.mode.startswith(("I", "F")):
        raise ValueError("16-bit images are not supported, convert the image to 8-bit first")
    if min(image.size) < MIN_IMAGE_SIDE:
        raise ValueError(f"Image is too small, the minimum side is {MIN_IMAGE_SIDE} pixels")
    image = image.convert("RGB")                                # X-ray images are grayscale, so we convert them into 3 channels.
    X = np.asarray(image, dtype=np.float32)[np.newaxis, ...]    # (1, H, W, 3)
    logits = session.run([output_name], {input_name: preprocess_pytorch_style(X)})[0]
    probs = softmax(logits)[0]
    idx = int(probs.argmax())
    return CLASSES[idx], {c: float(p) for c, p in zip(CLASSES, probs)}


# %% Part Two: Uploading and Classifying Images (API)
app = FastAPI(title="COVID Classifier")


@app.get("/health")
def health():
    return {"status": "ok", "model": ONNX_PATH}


@app.post("/predict")
def predict_endpoint(file: UploadFile = File(...)):
    data = file.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File is too large")
    try:
        # predict() accepts a path or a file-like object
        label, probs = predict(io.BytesIO(data))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Not a valid image file")
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {
        "filename": file.filename,
        "prediction": label,
        "probabilities": {c: round(p, 4) for c, p in probs.items()},
    }
