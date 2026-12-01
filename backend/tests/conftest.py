import tests.env_setup  # noqa: F401  (environment first)

import psycopg
import pytest
from fastapi.testclient import TestClient

from core import readiness
from core.bootstrap import migrate
from core.db import transaction
from core.passwords import encode_password
from domain.seed import seed
from main import app

ADMIN_DSN = "postgresql://wangxu@127.0.0.1:18167/postgres"
TEST_DSN = tests.env_setup.os.environ["DATABASE_URL"]


class FakeRedis:
    def __init__(self):
        self.values = {}

    def ping(self):
        return True

    def set(self, key, value, ex=None):
        self.values[key] = value
        return True

    def get(self, key):
        return self.values.get(key)

    def exists(self, key):
        return 1 if key in self.values else 0


@pytest.fixture(scope="session")
def database():
    with psycopg.connect(ADMIN_DSN, autocommit=True) as admin:
        admin.execute("DROP DATABASE IF EXISTS wangxu_test")
        admin.execute("CREATE DATABASE wangxu_test")
    migrate()
    yield


@pytest.fixture()
def redis_stub(monkeypatch):
    stub = FakeRedis()
    monkeypatch.setattr(readiness, "cache", stub)
    return stub


@pytest.fixture()
def conn(database):
    with transaction() as connection:
        for table in (
            "clinic_loans", "fitted_rests", "rest_sweeps", "charge_discharge_logs",
            "cooling_models", "rest_history", "tool_packs", "garden_tools",
            "audit_events", "jobs",
        ):
            connection.execute(f"TRUNCATE TABLE {table} RESTART IDENTITY CASCADE")
        connection.execute("TRUNCATE TABLE users RESTART IDENTITY CASCADE")
        for role, password in (
            ("admin", "admin-pw"), ("operator", "operator-pw"), ("viewer", "viewer-pw"),
        ):
            connection.execute(
                "INSERT INTO users(username,password,role) VALUES (%s,%s,%s)",
                (role, encode_password(password), role),
            )
        seed(connection)


@pytest.fixture()
def client(redis_stub, conn):
    with TestClient(app) as test_client:
        yield test_client


def token(client, username, password):
    response = client.post("/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return f"Bearer {response.json()['access_token']}"


@pytest.fixture()
def auth(client):
    return {
        role: {"Authorization": token(client, role, f"{role}-pw")}
        for role in ("admin", "operator", "viewer")
    }


def drain_jobs(kind=None):
    """Process queued jobs through the production worker routine, synchronously."""
    from core.queue_worker import perform_one

    processed = 0
    while perform_one(kind):
        processed += 1
    return processed
