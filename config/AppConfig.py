from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    FREEAI_API_KEY: str
    FREEAI_BASE_URL: str
    LANGSMITH_TRACING: bool
    LANGSMITH_API_KEY: str
    LANGSMITH_PROJECT: str
    LANGSMITH_ENDPOINT: str

    class Config:
        env_file = ".env"


settings = Settings()
