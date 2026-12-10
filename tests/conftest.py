"""Shared fixtures. Database tests run against a throwaway database created on
the configured server and dropped afterwards; they skip when none is reachable,
so the rest of the suite stays offline."""

import uuid

import psycopg
import pytest
from psycopg import sql

from sec_risk_diff import db


@pytest.fixture(scope="session")
def pg_url():
    try:
        admin_url = db.database_url()
        admin = psycopg.connect(admin_url, autocommit=True, connect_timeout=3)
    except Exception as exc:  # no .env value, no server, wrong password...
        pytest.skip(f"no usable Postgres for database tests: {exc.__class__.__name__}")
    name = "secrisk_test_" + uuid.uuid4().hex[:8]
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    conninfo = psycopg.conninfo.conninfo_to_dict(admin_url)
    conninfo["dbname"] = name
    try:
        yield psycopg.conninfo.make_conninfo(**conninfo)
    finally:
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
        admin.close()


@pytest.fixture()
def conn(pg_url):
    """A migrated, empty schema for each test."""
    c = psycopg.connect(pg_url)
    c.execute("DROP SCHEMA public CASCADE")
    c.execute("CREATE SCHEMA public")
    c.commit()
    db.migrate(c)
    yield c
    c.rollback()
    c.close()
