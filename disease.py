from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session

from app.models.disease_model import classifier
from app.db import get_db, Prediction
from app.config import settings

router = APIRouter(prefix="/predict-disease", tags=["disease"])

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.post("")
async def predict_disease(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(400, "Unsupported file type. Upload JPEG/PNG/WEBP.")

    image_bytes = await file.read()
    if len(image_bytes) > settings.upload_max_size_mb * 1024 * 1024:
        raise HTTPException(400, f"File too large. Max {settings.upload_max_size_mb}MB.")

    try:
        results = classifier.predict(image_bytes, top_k=3)
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}")

    top = results[0]
    try:
        record = Prediction(
            top_label=top["label"],
            confidence=top["confidence"],
            raw_result=results,
        )
        db.add(record)
        db.commit()
    except Exception:
        db.rollback()  # don't fail the request if logging fails

    return {
        "predictions": results,
        "top_prediction": top,
    }
