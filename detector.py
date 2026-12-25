"""Image deepfake detector: MTCNN face detection + EfficientNet-B4 (SBI weights)."""
from pathlib import Path

import cv2
import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps

WEIGHTS = Path(__file__).parent / "models" / "FFc23.tar"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FACE_CONFIDENCE, PADDING, THRESHOLD, SIZE = 0.90, 0.0, 0.75, 380


def load_models():
    detector = MTCNN(keep_all=True, device=DEVICE)
    model = EfficientNet.from_name("efficientnet-b4", num_classes=2)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict({k.removeprefix("net."): v for k, v in state.items()})
    return detector, model.to(DEVICE).eval()


def load_image(source):
    """Read a path or uploaded file as an upright RGB array."""
    return np.array(ImageOps.exif_transpose(Image.open(source)).convert("RGB"))


def square_crop(image, box, padding=PADDING):
    x1, y1, x2, y2 = box
    side = int(max(x2 - x1, y2 - y1) * (1 + 2 * padding))
    left, top = (x1 + x2) // 2 - side // 2, (y1 + y2) // 2 - side // 2
    padded = cv2.copyMakeBorder(image, side, side, side, side, cv2.BORDER_REPLICATE)
    return padded[top + side: top + 2 * side, left + side: left + 2 * side]


def predict_image(image, detector, model):
    """Return one result per face; an empty list means no face was found."""
    boxes, probs = detector.detect(image)
    if boxes is None:
        return []
    results = []
    for box, confidence in zip(boxes, probs):
        if confidence < FACE_CONFIDENCE:
            continue
        box = tuple(map(int, box))
        crop = square_crop(image, box)
        x = np.array(Image.fromarray(crop).resize((SIZE, SIZE), Image.BILINEAR))
        x = torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            score = torch.softmax(model(x), dim=1)[0, 1].item()
        results.append({"box": box, "crop": crop, "fake_probability": score,
                        "verdict": "Fake" if score >= THRESHOLD else "Real"})
    return results


def annotate(image, results):
    """Draw numbered boxes: green for Real, red for Fake."""
    out = image.copy()
    thick = max(2, max(image.shape[:2]) // 250)
    scale = max(0.5, max(image.shape[:2]) / 1200)
    for n, r in enumerate(results, 1):
        x1, y1, x2, y2 = r["box"]
        colour = (220, 0, 0) if r["verdict"] == "Fake" else (0, 200, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
        cv2.putText(out, f"{n}: {r['verdict']}", (x1, max(int(30 * scale), y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick)
    return out
