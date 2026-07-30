from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from weather_platform.config.settings import DatabaseSettings


def create_database_engine(settings: DatabaseSettings) -> Engine:
    return create_engine(
        settings.sqlalchemy_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )


def create_session_factory(settings: DatabaseSettings) -> sessionmaker[Session]:
    return sessionmaker(
        bind=create_database_engine(settings),
        expire_on_commit=False,
        autoflush=False,
    )
