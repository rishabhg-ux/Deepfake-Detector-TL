import io
import tempfile
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import streamlit as st

import detector
import explain
import video

SAMPLES = Path(__file__).parent / "samples"
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}

st.set_page_config(page_title="Deepfake Detector", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return detector.load_models()


def summary(verdict, score, faces_label, faces, seconds):
    message = verdict if score is None else f"Likely {verdict}"
    {"Real": st.success, "Fake": st.error}.get(verdict, st.warning)(f"**{message}**")
    a, b, c = st.columns(3)
    label = "Highest person average (fake score)" if faces_label == "People" else "Highest face fake score"
    a.metric(label, "-" if score is None else f"{score:.1%}")
    b.metric(faces_label, faces)
    c.metric("Processing time", f"{seconds:.1f} s")
    with st.expander("How is Real or Fake decided?", expanded=True):
        st.markdown(
            "Every percentage is a **fake score**: 0% leans Real, 100% leans Fake. "
            "It is a model score, not a proven probability.\n\n"
            f"- **Images:** a face is Fake if its score is **{detector.THRESHOLD:.0%} or more**. "
            "The image is marked Fake if any face is.\n"
            f"- **Videos:** each person's frame scores are averaged. A person is Fake if the average is "
            f"**{video.THRESHOLD:.0%} or more**, and the video is Fake if any person is. "
            "Single frames are not counted as votes.")


def grid(pictures, captions, columns=6):
    cols = st.columns(columns)
    for i, (picture, caption) in enumerate(zip(pictures, captions)):
        cols[i % columns].image(picture, caption=caption)


def heatmaps(faces, captions):
    model = get_models()[1]
    st.caption("Red and yellow areas raised the Fake score most. Colours are relative to each "
               "face and do not prove where anything was edited.")
    grid([explain.grad_cam(cv2.resize(f["crop"], (380, 380)), model) for f in faces], captions)


def analyse_image(file):
    start = time.perf_counter()
    image = detector.load_image(file)
    with st.spinner("Checking faces..."):
        face_detector, model = get_models()
        faces = detector.predict_image(image, face_detector, model)
    seconds = time.perf_counter() - start

    if not faces:
        summary("No face detected", None, "Faces", 0, seconds)
        st.image(image, width=400)
        return

    fakes = sum(f["verdict"] == "Fake" for f in faces)
    summary("Fake" if fakes else "Real", max(f["fake_probability"] for f in faces),
            "Faces (flagged)", f"{len(faces)} ({fakes})", seconds)
    table, stable = explain.stress_test(image, faces, model)
    if not stable.all():
        st.warning(f"Unstable under compression: the result changed for {(~stable).sum()} "
                   "face(s). See the stress test tab.")

    captions = [f"Face {n}: {f['verdict']} | fake score {f['fake_probability']:.0%}"
                for n, f in enumerate(faces, 1)]
    result, crops, heat, stress = st.tabs(["Result", "Faces", "Heatmaps", "Stress test"])
    with result:
        left, right = st.columns(2)
        left.image(image, caption="Your image")
        right.image(detector.annotate(image, faces), caption="Detected faces")
    with crops:
        grid([f["crop"] for f in faces], captions)
    with heat:
        heatmaps(faces, captions)
    with stress:
        st.write("Each face is scored again after JPEG compression. Values are fake scores "
                 "from 0 to 1. Stable does not mean correct.")
        st.dataframe(table.round(3).assign(stable=stable))
        fig, ax = plt.subplots(figsize=(9, 3.5))
        for face, row in table.iterrows():
            ax.plot(list(table.columns), row.values, marker="o", label=face)
        ax.axhline(detector.THRESHOLD, ls="--", color="red", label="Threshold")
        ax.set(ylim=(0, 1), ylabel="Fake score")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)


def analyse_video(file):
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("upload" + Path(file.name).suffix)
        path.write_bytes(file.getvalue())
        with st.spinner("Checking video frames..."):
            out = video.predict_video(path, *get_models())
    people, frames = out["people"], out["frames"]
    summary(out["verdict"], out["score"], "People", len(people), time.perf_counter() - start)

    sampled, crops, heat, timeline = st.tabs(["Frames", "Faces", "Heatmaps", "Timeline"])
    with sampled:
        pictures = [f["image"].copy() for f in frames]
        captions = [f"{f['time']:.1f} s" for f in frames]
        for n, person in enumerate(people, 1):
            colour = (220, 0, 0) if person["verdict"] == "Fake" else (0, 200, 0)
            for r in person["faces"]:
                picture = pictures[r["frame"]]
                x1, y1, x2, y2 = r["box"]
                thick = max(2, picture.shape[1] // 150)
                cv2.rectangle(picture, (x1, y1), (x2, y2), colour, thick)
                cv2.putText(picture, f"P{n}", (x1, max(40, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            max(1.0, picture.shape[1] / 500), colour, thick)
                captions[r["frame"]] += f" | P{n}: {r['fake_probability']:.0%}"
        grid(pictures, captions, columns=4)
        st.caption("P1, P2 = person number. Box colour shows that person's overall result "
                   "(green Real, red Fake). Percentages are fake scores for that frame.")
    with crops:
        for n, person in enumerate(people, 1):
            st.write(f"**Person {n}: {person['verdict']}** | average fake score {person['score']:.1%} "
                     f"(Fake if {video.THRESHOLD:.0%} or more)")
            grid([r["crop"] for r in person["faces"]],
                 [f"{r['time']:.1f} s | fake score {r['fake_probability']:.0%}" for r in person["faces"]])
    with heat:
        if people:
            top = [max(p["faces"], key=lambda r: r["fake_probability"]) for p in people]
            heatmaps(top, [f"Person {n}, highest-scoring frame" for n in range(1, len(top) + 1)])
    with timeline:
        if people:
            fig, ax = plt.subplots(figsize=(10, 3.5))
            for n, person in enumerate(people, 1):
                ax.plot([r["time"] for r in person["faces"]],
                        [r["fake_probability"] for r in person["faces"]],
                        marker="o", label=f"Person {n}")
            ax.axhline(video.THRESHOLD, ls="--", color="red", label="Video threshold")
            ax.set(ylim=(0, 1), xlabel="Time (s)", ylabel="Fake score")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)


with st.sidebar:
    st.header("How it works")
    st.write("1. MTCNN finds faces\n2. EfficientNet-B4 (Self-Blended Images weights) scores them\n"
             "3. Videos: 8 frames, averaged per person")
    st.header("Test results")
    st.write("Celeb-DF v2, 518 test videos: AUC 0.907, balanced accuracy 82.4%.")
    st.header("Limitations")
    st.write("About 1 in 5 real test videos was flagged as fake. Compression can hide fakes. "
             "A result is not proof.")

st.title("Deepfake Detector")
st.write("Check the faces in a photo or short video for signs of manipulation.")

choice = st.radio("Input", ["Upload a file", "Try a sample"], horizontal=True)
file = None
if choice == "Upload a file":
    file = st.file_uploader("Image or video", type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])
else:
    names = sorted(p.name for p in SAMPLES.iterdir()
                   if p.suffix.lower() in IMAGE_TYPES | {".mp4"})
    name = st.selectbox("Sample file", names, index=None, placeholder="Choose a sample")
    if name:
        file = io.BytesIO((SAMPLES / name).read_bytes())
        file.name = name

if file:
    try:
        if Path(file.name).suffix.lower() in IMAGE_TYPES:
            analyse_image(file)
        else:
            analyse_video(file)
    except (OSError, ValueError) as error:
        st.error(f"Could not process this file: {error}. Try another image or video.")
