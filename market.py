from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db import get_db
from app.models.price_model import get_price_history, forecast_prices, build_recommendation

router = APIRouter(prefix="/market-price", tags=["market"])


@router.get("")
def market_price(
    crop: str = Query(..., description="Crop name, e.g. 'rice', 'potato'"),
    district: Optional[str] = None,
    db: Session = Depends(get_db),
):
    history = get_price_history(db, crop=crop, district=district)
    forecast = forecast_prices(history, horizon_days=7)
    recommendation = build_recommendation(history, forecast)

    return {
        "crop": crop,
        "district": district,
        "history": [
            {"date": h.recorded_date, "price_per_maund": h.price_per_maund} for h in history
        ],
        "forecast_next_7_days": forecast,
        "recommendation_bn": recommendation,
    }
