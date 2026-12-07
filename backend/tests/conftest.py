"""Shared pytest fixtures for the backend test-suite.

The tests run against a temporary SQLite database and a temporary storage
directory so that the developer's working data is never touched.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
for p in (str(BACKEND_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# --- configure the environment BEFORE importing the application -----------
_TMP = Path(tempfile.mkdtemp(prefix="flood_test_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["STORAGE_DIR"] = str(_TMP / "storage")
os.environ["MAX_UPLOAD_MB"] = "5"
os.environ["CORS_ORIGINS"] = "http://localhost:5173"

from fastapi.testclient import TestClient  # noqa: E402

from app.database.init_db import init_db  # noqa: E402
from app.database.session import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _database():
    init_db()
    yield


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def sample_image(tmp_path) -> Path:
    """A small but genuine raster image (no synthetic dataset is used for
    training; this is only an upload-validation fixture)."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(7)
    arr = rng.integers(40, 210, size=(320, 480, 3), dtype=np.uint8)
    img = Image.fromarray(arr, "RGB")
    path = tmp_path / "sample.png"
    img.save(path)
    return path


@pytest.fixture()
def sample_pair(tmp_path):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(11)
    base = rng.integers(50, 200, size=(256, 256, 3), dtype=np.uint8)
    pre = tmp_path / "pre.png"
    post = tmp_path / "post.png"
    Image.fromarray(base, "RGB").save(pre)
    Image.fromarray(np.clip(base.astype(int) + 30, 0, 255).astype(np.uint8), "RGB").save(post)
    return pre, post
