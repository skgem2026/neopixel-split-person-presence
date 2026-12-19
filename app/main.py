"""NeoPixel web app: REST API for the camera and edge-server halves, plus the browser UI.

Run from the repository root:
    uvicorn app.main:app --reload
then open http://127.0.0.1:8000
"""
import base64
import csv
import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from . import codec
from .service import Camera, EdgeServer, Registry, latency_ms

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
MAX_UPLOAD = 10 * 1024 * 1024

app = FastAPI(title="NeoPixel split person detection", version="1.0")
registry = Registry()
camera = Camera(registry)
server = EdgeServer(registry)


async def read_image(upload: UploadFile) -> Image.Image:
    data = await upload.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file is not a readable image.")


def check_key(key: str):
    if key not in registry.splits:
        raise HTTPException(404, f"Unknown configuration '{key}'.")


def png_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def jpeg_size(img, quality=75):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.tell()


@app.get("/api/configs")
def configs():
    return {"configs": registry.configs(), "random_weights": registry.random_weights,
            "reference_models": ["NeoPixelCNN (all on camera)"]
            + (["MobileNetV2 (all on server)"] if registry.mobilenet is not None else [])}


@app.post("/api/camera/encode")
async def camera_encode(image: UploadFile = File(...), key: str = Form(...)):
    """Camera side: returns the exact bytes the camera would transmit."""
    check_key(key)
    img = await read_image(image)
    small, message, ms = camera.encode(img, key)
    payload = codec.payload_size(message)
    return {
        "key": key,
        "message_b64": base64.b64encode(message).decode(),
        "header_bytes": codec.HEADER.size,
        "payload_bytes": payload,
        "raw_frame_bytes": small.width * small.height * 3,
        "jpeg75_bytes": jpeg_size(small),
        "camera_ms_on_this_pc": round(ms, 2),
        "estimated_latency_ms": latency_ms(registry.splits[key].split, payload),
        "preview_png_b64": png_b64(small),
    }


@app.post("/api/server/infer")
async def server_infer(request: Request, key: str = Query(...)):
    """Edge-server side: body is the raw message (application/octet-stream)."""
    check_key(key)
    message = await request.body()
    try:
        probs, ms = server.infer(message, key)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"key": key, "received_bytes": len(message), "probabilities": probs,
            "prediction": max(probs, key=probs.get), "server_ms_on_this_pc": round(ms, 2)}


@app.post("/api/reference")
async def reference(image: UploadFile = File(...)):
    img = await read_image(image)
    return {"models": server.reference(img)}


def read_csv(name):
    path = TABLES / name
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@app.get("/api/results")
def results():
    figures = sorted(p.name for p in FIGURES.glob("*.png")) if FIGURES.exists() else []
    return {"model_comparison": read_csv("model_comparison.csv"),
            "split_results": read_csv("split_results.csv"),
            "search_algorithms": read_csv("search_algorithms.csv"),
            "classical_classifiers": read_csv("classical_classifiers.csv"),
            "figures": figures}


if FIGURES.exists():
    app.mount("/figures", StaticFiles(directory=FIGURES), name="figures")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
