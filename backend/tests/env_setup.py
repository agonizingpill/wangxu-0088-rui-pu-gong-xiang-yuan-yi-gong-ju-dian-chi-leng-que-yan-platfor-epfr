import os

os.environ.setdefault("DATABASE_URL", "postgresql://wangxu@127.0.0.1:18167/wangxu_test")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6390/0")
os.environ.setdefault("PROJECT_ID", "wangxu-test")
os.environ.setdefault("JWT_SECRET", "test-jwt-secret-that-is-long-enough-0001")
os.environ.setdefault("SEED_DEMO", "true")
