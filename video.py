"""Video deepfake detector built on the image detector in detector.py."""
import cv2
import numpy as np

import detector

FRAMES, THRESHOLD, MIN_HITS = 8, 0.65, 2


def sample_frames(path, count=FRAMES):
    """Return frames spread evenly across the video."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    for index in np.unique(np.linspace(0, max(total - 1, 0), count).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            frames.append({"time": float(index / fps),
                           "image": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)})
    cap.release()
    return frames


def same_face(a, b):
    wa, wb = a[2] - a[0], b[2] - b[0]
    distance = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return distance < max(wa, wb) and 0.5 < wa / wb < 2


def track_faces(frames):
    """Group detections by person and drop those seen only once."""
    tracks = []
    for index, f in enumerate(frames):
        used = set()
        for r in f["results"]:
            match = next((i for i, t in enumerate(tracks)
                          if i not in used and same_face(t[-1]["box"], r["box"])), None)
            if match is None:
                tracks.append([])
                match = len(tracks) - 1
            tracks[match].append({**r, "time": f["time"], "frame": index})
            used.add(match)
    hits = min(MIN_HITS, len(frames))
    return [t for t in tracks if len(t) >= hits]


def predict_video(path, face_detector, model):
    frames = sample_frames(path)
    if not frames:
        raise ValueError("Could not read any frames from this video.")
    for f in frames:
        f["results"] = detector.predict_image(f["image"], face_detector, model)

    people = []
    for track in track_faces(frames):
        score = float(np.mean([r["fake_probability"] for r in track]))
        people.append({"faces": track, "score": score,
                       "verdict": "Fake" if score >= THRESHOLD else "Real"})

    if not people:
        verdict, score = "No face detected", None
    else:
        score = max(p["score"] for p in people)
        verdict = "Fake" if score >= THRESHOLD else "Real"
    return {"frames": frames, "people": people, "verdict": verdict, "score": score}
