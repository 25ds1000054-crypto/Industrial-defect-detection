
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

import streamlit as st

from contextlib import asynccontextmanager
from PIL import Image
from pathlib import Path
import tempfile
import base64
import io
import numpy as np

from fastapi.staticfiles import StaticFiles

from backend.inference import load_models, predict

from fastapi.middleware.cors import CORSMiddleware



# Load models once when the application starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading defect detection models...")

    app.state.models = load_models()

    print("All models loaded successfully!")

    yield

    print("Application shutting down...")


app = FastAPI(
    title="Industrial Surface Defect Detection API",
    description="Detects four defect categories using a SegFormer ensemble and U-Net.",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Industrial Surface Defect Detection API",
        "status": "Running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": hasattr(app.state, "models")
    }


@app.post("/predict")
async def predict_defects(file: UploadFile = File(...)):

    # Validate image format
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format."
        )

    temp_path = None

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        # Validate that the uploaded file is a readable image
        try:
            image = Image.open(io.BytesIO(contents))
            image.verify()
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Invalid image file."
            )

        # Save temporarily because the existing inference function
        # accepts an image file path.
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temp_file:

            temp_file.write(contents)
            temp_path = temp_file.name

        # Run ensemble inference
        results, masks = predict(
            temp_path,
            app.state.models
        )

        # Encode each binary mask as a PNG image in Base64
        encoded_masks = {}

        for class_name, mask in masks.items():

            mask_image = Image.fromarray(
                (mask.astype(np.uint8) * 255)
            )

            buffer = io.BytesIO()
            mask_image.save(buffer, format="PNG")

            encoded_masks[class_name] = base64.b64encode(
                buffer.getvalue()
            ).decode("utf-8")

        return {
            "filename": file.filename,
            "results": results,
            "masks": encoded_masks
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

    finally:
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app.mount(
    "/",
    StaticFiles(directory=FRONTEND_DIR, html=True),
    name="frontend"
)
