"""NeoPixel demo front end.

Upload a photo and pick a split point and bit width. The app runs the
camera half of the split model, shows how many bytes would be sent to the
edge server, then runs the server half and shows the prediction next to the
unsplit NeoPixelCNN.

Run from the repository root after the notebook has saved its models:
    pip install -r requirements.txt
    python app/app.py
"""
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import IMG_SIZE, NeoPixelCNN, SplitNeoPixel  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parents[1] / "outputs" / "models"
CLASS_NAMES = ["no person", "person"]
TF = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

base = NeoPixelCNN()
base.load_state_dict(torch.load(MODEL_DIR / "neopixel_cnn.pt", map_location="cpu"))
base.eval()

SPLITS = {}
for path in sorted(MODEL_DIR.glob("split*_*bit.pt")):
    k, bits = path.stem.replace("split", "").replace("bit", "").split("_")
    m = SplitNeoPixel(base, int(k), int(bits))
    m.load_state_dict(torch.load(path, map_location="cpu"))
    SPLITS[f"after stage {k}, {bits}-bit"] = m.eval()


def preprocess(img):
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((IMG_SIZE, IMG_SIZE))
    return img, TF(img).unsqueeze(0)


@torch.no_grad()
def predict(image, split_name):
    if image is None:
        return None, {}, {}, ""
    small, x = preprocess(Image.fromarray(image))
    full = F.softmax(base(x), 1)[0]
    m = SPLITS[split_name]
    z = m.camera(x)                      # what the camera would transmit
    split = F.softmax(m.server(z), 1)[0]
    info = (f"**Camera sends {m.payload_bytes():,.0f} bytes** "
            f"({z.shape[1]}x{z.shape[2]}x{z.shape[3]} values at {m.bits} bits each), "
            f"instead of a {IMG_SIZE}x{IMG_SIZE} RGB frame ({IMG_SIZE * IMG_SIZE * 3:,} bytes raw).")
    return (np.asarray(small),
            {CLASS_NAMES[i]: float(full[i]) for i in range(2)},
            {CLASS_NAMES[i]: float(split[i]) for i in range(2)},
            info)


with gr.Blocks(title="NeoPixel: split person detection") as demo:
    gr.Markdown("# NeoPixel: person presence split between an IoT camera and an edge server\n"
                "Upload a photo, choose where the CNN is cut, and compare the split prediction with the full model.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(label="Photo", type="numpy")
            choice = gr.Dropdown(list(SPLITS), value=next(iter(SPLITS)), label="Split point and bits per value")
            btn = gr.Button("Run", variant="primary")
        with gr.Column():
            seen = gr.Image(label="What the camera sees (96x96)")
            payload = gr.Markdown()
            out_split = gr.Label(label="Split model (camera + server)")
            out_full = gr.Label(label="Unsplit NeoPixelCNN")
    btn.click(predict, [inp, choice], [seen, out_full, out_split, payload])

if __name__ == "__main__":
    demo.launch()
