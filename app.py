import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import streamlit as st

import detector
import video

st.set_page_config(page_title="Deepfake Detector", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return detector.load_models()


def show_verdict(verdict, score=None):
    text = f"**{verdict}**" if score is None else f"**Likely {verdict}** (fake score {score:.1%})"
    {"Real": st.success, "Fake": st.error}.get(verdict, st.warning)(text)


def show_faces(crops, captions, columns=6):
    cols = st.columns(columns)
    for i, (crop, caption) in enumerate(zip(crops, captions)):
        cols[i % columns].image(cv2.resize(crop, (224, 224)), caption=caption)


def analyse_image(file):
    image = detector.load_image(file)
    with st.spinner("Checking faces..."):
        faces = detector.predict_image(image, *get_models())

    left, right = st.columns(2)
    left.image(image, caption="Your image")
    right.image(detector.annotate(image, faces), caption=f"{len(faces)} face(s) detected")
    if not faces:
        show_verdict("No face detected")
        return

    fakes = sum(f["verdict"] == "Fake" for f in faces)
    top = max(f["fake_probability"] for f in faces)
    st.subheader("Result")
    show_verdict("Fake" if fakes else "Real", top)
    st.write(f"{fakes} of {len(faces)} face(s) flagged as fake.")
    show_faces([f["crop"] for f in faces],
               [f"Face {n}: {f['verdict']}, {f['fake_probability']:.0%}"
                for n, f in enumerate(faces, 1)])


def analyse_video(file):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("upload" + Path(file.name).suffix)
        path.write_bytes(file.getvalue())
        with st.spinner("Checking video frames..."):
            out = video.predict_video(path, *get_models())

    st.subheader("Result")
    show_verdict(out["verdict"], out["score"])
    frames = out["frames"]

    st.subheader("Sampled frames")
    cols = st.columns(4)
    for i, frame in enumerate(frames):
        boxed = detector.annotate(frame["image"], frame["results"]) if frame["results"] else frame["image"]
        cols[i % 4].image(boxed, caption=f"{frame['time']:.1f} s")
    st.caption("Box labels are single-frame results. The video result uses each person's average.")
    if not out["people"]:
        return

    fig, ax = plt.subplots(figsize=(10, 3.5))
    for n, person in enumerate(out["people"], 1):
        st.subheader(f"Person {n}: {person['verdict']}, average {person['score']:.1%}")
        show_faces([r["crop"] for r in person["faces"]],
                   [f"{r['time']:.1f} s, {r['fake_probability']:.0%}" for r in person["faces"]])
        ax.plot([r["time"] for r in person["faces"]],
                [r["fake_probability"] for r in person["faces"]], marker="o", label=f"Person {n}")
    ax.axhline(video.THRESHOLD, ls="--", color="red", label="Video threshold (for averages)")
    ax.set(ylim=(0, 1), xlabel="Time (s)", ylabel="Fake score")
    ax.legend()
    st.subheader("Fake score over time")
    st.pyplot(fig)
    plt.close(fig)


st.title("Deepfake Detector")
st.write("Upload a photo or a short video to check each face for signs of manipulation.")
st.info("This is a student project. Results can be wrong, and compressed files can hide fakes. "
        "Do not treat a result as proof.")

file = st.file_uploader("Choose an image or video",
                        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])
if file:
    try:
        if Path(file.name).suffix.lower() in {".jpg", ".jpeg", ".png"}:
            analyse_image(file)
        else:
            analyse_video(file)
    except (OSError, ValueError) as error:
        st.error(f"Could not process this file: {error}. Try another image or video.")
