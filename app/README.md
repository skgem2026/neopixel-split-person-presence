# NeoPixel web front end

A FastAPI back end with a plain HTML/CSS/JavaScript page. It simulates the two devices of the split system:

| Part | Code | What it does |
|---|---|---|
| IoT camera | `service.Camera` | resize to 96×96, run NeoPixelCNN up to the split point, 1×1 encoder, b-bit quantization, pack bits |
| Radio link | `codec.py` | 11-byte header (`NP`, version, split, bits, C, H, W) + features packed MSB first |
| Edge server | `service.EdgeServer` | check and unpack the message, decoder, remaining stages, classifier |

## Run

```bash
pip install -r requirements.txt
bash scripts/fetch_outputs.sh      # or copy the .pt files by hand, see below
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000.

### Getting the trained weights

The weights are produced by the Kaggle notebook and are not committed. Either run `scripts/fetch_outputs.sh`
(Kaggle CLI with an API token), or open the notebook on Kaggle → **Output** tab → download `outputs/models/` and put
the `.pt` files in `outputs/models/` of this repository. The app loads `neopixel_cnn.pt`, every
`split<k>_<b>bit.pt` / `ga_split<k>_<c>ch_<b>bit.pt`, and `mobilenetv2.pt` if present.

Environment variables:

- `NEOPIXEL_MODEL_DIR`: another folder with the weights.
- `NEOPIXEL_ALLOW_RANDOM=1`: start with untrained weights when no files are found (for trying the interface only;
  predictions are meaningless).

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/configs` | | available split configurations with payload size, camera MACs, latency estimates |
| POST | `/api/camera/encode` | multipart `image`, `key` | base64 message, header/payload/raw/JPEG sizes, camera time, preview |
| POST | `/api/server/infer?key=` | raw message bytes (`application/octet-stream`) | probabilities, prediction, bytes received, server time |
| POST | `/api/reference` | multipart `image` | P(person) from the unsplit NeoPixelCNN and MobileNetV2 |
| GET | `/api/results` | | CSV tables and figure list from `outputs/` |

Errors: 400 for a bad image or a corrupt message, 404 for an unknown configuration, 413 for uploads over 10 MB.

Latency estimates assume a ~100 MMAC/s microcontroller and link speeds of 250 kbit/s (BLE) and 10 Mbit/s (Wi-Fi).

## Tests

```bash
pytest -q
```

`tests/test_codec.py` checks the pack/unpack round trip for 1, 2, 4 and 8 bits and that payload sizes match the
notebook. `tests/test_api.py` runs the full camera → server round trip through the API.
