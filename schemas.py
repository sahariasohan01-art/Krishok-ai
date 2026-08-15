from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class TreatmentInfo(BaseModel):
    bn_name: str
    advice_bn: str
    advice_en: str


class DiseasePrediction(BaseModel):
    label: str
    confidence: float
    treatment: Optional[TreatmentInfo] = None


class DiseasePredictionResponse(BaseModel):
    predictions: list[DiseasePrediction]
    top_prediction: DiseasePrediction


class MarketPricePoint(BaseModel):
    date: datetime
    price_per_maund: float


class MarketPriceResponse(BaseModel):
    crop: str
    district: Optional[str] = None
    history: list[MarketPricePoint]
    forecast_next_7_days: list[MarketPricePoint]
    recommendation_bn: str
