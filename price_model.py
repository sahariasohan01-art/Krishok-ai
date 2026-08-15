from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy.orm import Session

from app.db import MarketPrice


def get_price_history(db: Session, crop: str, district: Optional[str] = None, days: int = 60):
    query = db.query(MarketPrice).filter(MarketPrice.crop == crop)
    if district:
        query = query.filter(MarketPrice.district == district)
    since = datetime.utcnow() - timedelta(days=days)
    query = query.filter(MarketPrice.recorded_date >= since)
    return query.order_by(MarketPrice.recorded_date.asc()).all()


def forecast_prices(history: list[MarketPrice], horizon_days: int = 7):
    """Forecasts the next `horizon_days` prices.

    Uses Prophet if enough history exists (>= 14 points); otherwise falls
    back to a simple moving-average trend so the endpoint always returns
    something sensible during early data collection.
    """
    if len(history) >= 14:
        try:
            from prophet import Prophet
            import pandas as pd

            df = pd.DataFrame({
                "ds": [h.recorded_date for h in history],
                "y": [h.price_per_maund for h in history],
            })
            model = Prophet(daily_seasonality=False, weekly_seasonality=True)
            model.fit(df)
            future = model.make_future_dataframe(periods=horizon_days)
            forecast = model.predict(future)
            tail = forecast.tail(horizon_days)
            return [
                {"date": row.ds, "price_per_maund": round(row.yhat, 2)}
                for row in tail.itertuples()
            ]
        except ImportError:
            pass  # prophet not installed — fall through to moving average

    # Fallback: simple moving-average + linear trend extrapolation
    if not history:
        return []
    prices = [h.price_per_maund for h in history[-7:]]
    avg = sum(prices) / len(prices)
    trend = (prices[-1] - prices[0]) / max(len(prices) - 1, 1) if len(prices) > 1 else 0

    last_date = history[-1].recorded_date
    return [
        {
            "date": last_date + timedelta(days=i + 1),
            "price_per_maund": round(avg + trend * (i + 1), 2),
        }
        for i in range(horizon_days)
    ]


def build_recommendation(history: list[MarketPrice], forecast: list[dict]) -> str:
    if not history or not forecast:
        return "পর্যাপ্ত তথ্য নেই। আরও কিছুদিন পর আবার চেষ্টা করুন।"

    current_price = history[-1].price_per_maund
    predicted_price = forecast[-1]["price_per_maund"]

    if predicted_price > current_price * 1.05:
        return f"দাম বাড়ার সম্ভাবনা আছে ({current_price:.0f} → {predicted_price:.0f} টাকা/মণ)। কিছুদিন অপেক্ষা করতে পারেন।"
    elif predicted_price < current_price * 0.95:
        return f"দাম কমার সম্ভাবনা আছে ({current_price:.0f} → {predicted_price:.0f} টাকা/মণ)। এখনই বিক্রি করা ভালো হতে পারে।"
    else:
        return "দাম মোটামুটি স্থিতিশীল থাকার সম্ভাবনা আছে।"
