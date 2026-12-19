import io
import os

os.environ.setdefault("NEOPIXEL_ALLOW_RANDOM", "1")  # use trained weights if outputs/models has them

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def jpeg(w=160, h=120):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 90, 60)).save(buf, format="JPEG")
    return buf.getvalue()


def test_index_and_configs():
    assert client.get("/").status_code == 200
    data = client.get("/api/configs").json()
    assert data["configs"]


@pytest.fixture(scope="module")
def first_key():
    return client.get("/api/configs").json()["configs"][0]["key"]


def test_camera_then_server(first_key):
    r = client.post("/api/camera/encode", files={"image": ("f.jpg", jpeg(), "image/jpeg")}, data={"key": first_key})
    assert r.status_code == 200
    cam = r.json()
    import base64
    message = base64.b64decode(cam["message_b64"])
    assert len(message) == cam["payload_bytes"] + cam["header_bytes"]
    r2 = client.post(f"/api/server/infer?key={first_key}", content=message,
                     headers={"Content-Type": "application/octet-stream"})
    assert r2.status_code == 200
    probs = r2.json()["probabilities"]
    assert abs(sum(probs.values()) - 1) < 1e-3


def test_server_rejects_corrupt_message(first_key):
    r = client.post(f"/api/server/infer?key={first_key}", content=b"NP\x01garbage",
                    headers={"Content-Type": "application/octet-stream"})
    assert r.status_code == 400


def test_bad_inputs(first_key):
    assert client.post("/api/camera/encode", files={"image": ("f.txt", b"hello", "text/plain")},
                       data={"key": first_key}).status_code == 400
    assert client.post("/api/camera/encode", files={"image": ("f.jpg", jpeg(), "image/jpeg")},
                       data={"key": "nope"}).status_code == 404


def test_results():
    data = client.get("/api/results").json()
    assert "model_comparison" in data and "figures" in data
