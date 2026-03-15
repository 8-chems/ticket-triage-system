from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    groq_api_key: str = ""

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_input_topic: str = "support-tickets-raw"
    kafka_output_topic: str = "support-tickets-triaged"
    kafka_group_id: str = "ticket-triage-group"
    kafka_sasl_username: str = ""
    kafka_sasl_password: str = ""

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment: str = "ticket-classifier"

    api_host: str = "0.0.0.0"
    api_port: int = 8001

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()
