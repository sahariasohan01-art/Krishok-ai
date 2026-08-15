from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "KrishokBondhu AI API"
    environment: str = "development"

    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/krishokbondhu"
    redis_url: str = "redis://localhost:6379/0"

    # Auth
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24

    # Model
    disease_model_path: str = "weights/best_disease_model.pt"
    use_stub_model: bool = True  # set False once you have a trained model
    num_classes: int = 20

    # Google Cloud (Bangla STT/TTS) — leave blank to disable voice endpoint
    google_application_credentials: str = ""

    # Storage
    upload_max_size_mb: int = 8

    class Config:
        env_file = ".env"


settings = Settings()
