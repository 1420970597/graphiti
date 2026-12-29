from functools import lru_cache
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends
from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict  # type: ignore

# Before 1.0, the import of graphiti_core made this same call. The installed package
# is in server/.venv, so its search also found server/.env first. load_dotenv() does
# not replace a variable that is set, and Settings reads names without case, as before.
load_dotenv()


class Settings(BaseSettings):
    openai_api_key: str = Field(
        validation_alias=AliasChoices('LLM_API_KEY', 'OPENAI_API_KEY'),
        repr=False,
        exclude=True,
    )
    openai_base_url: str | None = Field(
        None, validation_alias=AliasChoices('LLM_BASE_URL', 'OPENAI_BASE_URL')
    )
    model_name: str | None = Field(
        None, validation_alias=AliasChoices('LLM_MODEL_ID', 'MODEL_NAME')
    )
    embedding_model_id: str | None = Field(None)
    embedding_api_key: str | None = Field(None, repr=False, exclude=True)
    embedding_base_url: str | None = Field(None)
    graphiti_embedding_model: str = Field(
        'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    )
    graphiti_embedding_cache_path: str = Field('/data/models')
    neo4j_uri: str | None = Field(None)
    neo4j_user: str | None = Field(None)
    neo4j_password: str | None = Field(None, repr=False, exclude=True)
    falkordb_host: str | None = Field(None)
    falkordb_port: int | None = Field(None)
    falkordb_database: str | None = Field(None)
    db_backend: str = Field('neo4j')
    business_database_path: str = Field('business.db')
    business_graph_ingestion_state_path: str | None = Field(None)
    business_graph_ingestion_window: int = Field(default=4, ge=1, le=64)
    business_storage_path: str = Field('business-data/documents')
    business_auth_bootstrap_username: str | None = Field(None)
    business_auth_bootstrap_password: SecretStr | None = Field(None, repr=False, exclude=True)
    business_auth_token_ttl_seconds: int = Field(43200, ge=60, le=604800)
    business_session_cookie_name: str = Field('graphiti_business_session')
    business_csrf_cookie_name: str = Field('graphiti_business_csrf')
    business_session_cookie_secure: bool = Field(default=True)
    business_session_cookie_samesite: str = Field('lax')
    business_scenario_review_separation: bool = Field(default=False)
    business_trust_proxy_headers: bool = Field(default=False)
    business_worker_concurrency: int = Field(default=4, ge=1, le=16)
    business_page_enrichment_concurrency: int = Field(default=2, ge=1, le=4)
    business_job_active_limit: int = Field(default=200, ge=1)
    business_job_actor_active_limit: int = Field(default=50, ge=1)
    business_model_call_concurrency: int = Field(default=4, ge=1, le=16)
    business_model_call_actor_concurrency: int = Field(default=1, ge=1, le=4)
    business_model_call_actor_window_limit: int = Field(default=30, ge=1)
    # The receipt window is one day, so a longer rolling window would be trimmed early.
    business_model_call_actor_window_seconds: int = Field(default=900, ge=1, le=86400)
    business_retention_archive_path: str | None = Field(None)
    business_session_retention_days: int = Field(default=30, ge=1)
    business_job_event_retention_days: int = Field(default=90, ge=1)
    business_job_retention_days: int = Field(default=90, ge=1)
    business_export_manifest_retention_days: int = Field(default=365, ge=1)
    business_export_download_validity_days: int = Field(default=7, ge=1, le=3650)
    business_retention_batch_size: int = Field(default=200, ge=1, le=5000)
    business_retention_max_batches: int = Field(default=5, ge=1, le=100)
    business_retention_sweep_interval_seconds: int = Field(default=3600, ge=1, le=86400)
    # 1.0 keeps the default full request audit; lower values may sample only
    # the exact non-sensitive successful metadata reads in business_app.
    business_audit_read_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator('openai_base_url', 'model_name', 'embedding_model_id', 'embedding_base_url')
    @classmethod
    def normalize_optional_settings(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None

    model_config = SettingsConfigDict(env_file='.env', extra='ignore')


@lru_cache
def get_settings():
    return Settings()  # type: ignore[call-arg]


ZepEnvDep = Annotated[Settings, Depends(get_settings)]
