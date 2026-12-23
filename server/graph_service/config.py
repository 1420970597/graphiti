from functools import lru_cache
from typing import Annotated, Literal, get_args

from dotenv import load_dotenv
from fastapi import Depends
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict  # type: ignore

# Before 1.0, the import of graphiti_core made this same call. The installed package
# is in server/.venv, so its search also found server/.env first. load_dotenv() does
# not replace a variable that is set, and Settings reads names without case, as before.
load_dotenv()

DbBackend = Literal['neo4j', 'falkordb']
DB_BACKEND_NAMES: tuple[str, ...] = get_args(DbBackend)


def db_backend_error(value: object) -> str:
    allowed = ', '.join(repr(name) for name in DB_BACKEND_NAMES)
    return f'Invalid DB_BACKEND {value!r}: expected one of {allowed} (case-sensitive)'


class Settings(BaseSettings):
    openai_api_key: str
    openai_base_url: str | None = Field(None)
    model_name: str | None = Field(None)
    neo4j_uri: str | None = Field(None)
    neo4j_user: str | None = Field(None)
    neo4j_password: str | None = Field(None)
    falkordb_host: str | None = Field(None)
    falkordb_port: int | None = Field(None)
    falkordb_database: str | None = Field(None)
    db_backend: DbBackend = Field('neo4j')

    @field_validator('db_backend', mode='before')
    @classmethod
    def validate_db_backend(cls, value: object) -> object:
        if isinstance(value, str) and value not in DB_BACKEND_NAMES:
            raise ValueError(db_backend_error(value))
        return value

    model_config = SettingsConfigDict(env_file='.env', extra='ignore')


@lru_cache
def get_settings():
    return Settings()  # type: ignore[call-arg]


ZepEnvDep = Annotated[Settings, Depends(get_settings)]
