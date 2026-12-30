"""Extra checks that help a user judge a result."""
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

import detector

QUALITIES = [95, 75, 50]


def face_tensor(crop):
    x = np.array(Image.fromarray(crop).resize((detector.SIZE, detector.SIZE), Image.BILINEAR))
    return torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0).to(detector.DEVICE)


def score_crop(crop, model):
    with torch.inference_mode():
        return torch.softmax(model(face_tensor(crop)), dim=1)[0, 1].item()


def jpeg(image, quality):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def stress_test(image, faces, model):
    """Score the same face boxes on the original and on compressed copies."""
    versions = {"Original": image, **{f"JPEG {q}": jpeg(image, q) for q in QUALITIES}}
    table = pd.DataFrame(
        {name: [score_crop(detector.square_crop(picture, f["box"]), model) for f in faces]
         for name, picture in versions.items()},
        index=[f"Face {n}" for n in range(1, len(faces) + 1)])
    verdicts = table >= detector.THRESHOLD
    stable = verdicts.eq(verdicts["Original"], axis=0).all(axis=1)
    return table, stable


def grad_cam(crop, model):
    """Heatmap of the face regions that pushed the model towards Fake."""
    features = model.extract_features(face_tensor(crop).requires_grad_(True))
    pooled = model._avg_pooling(features).flatten(1)
    logits = model._fc(model._dropout(pooled))
    target = logits[0, 1] - logits[0, 0]                      # Fake relative to Real
    gradients = torch.autograd.grad(target, features)[0]

    weights = gradients.mean(dim=(2, 3), keepdim=True)        # importance of each map
    cam = torch.relu((weights * features).sum(dim=1))[0].detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()                                 # relative to this face only

    height, width = crop.shape[:2]
    cam = cv2.resize(cam, (width, height))
    colours = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    colours = cv2.cvtColor(colours, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(crop, 0.6, colours, 0.4, 0)
