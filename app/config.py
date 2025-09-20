from pydantic import BaseModel
from typing import List

class Settings(BaseModel):
    APP_VERSION: str = "0.3.0"
    CORS_ALLOW_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost"]
    MAX_COMMITS: int = 500
    MIN_CLUSTER_SIZE: int = 8
    MIN_SAMPLES: int = 3
    EMBED_MODEL_NAME: str = "all-MiniLM-L6-v2"
    USE_BERTOPIC_DEFAULT: bool = True
    TIMEOUT_SECONDS: int = 60

settings = Settings()
