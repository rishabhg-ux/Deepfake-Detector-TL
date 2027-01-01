# Deepfake Detector

Detects faces in images and short videos and predicts whether they are Real or Fake. A Streamlit app lets you upload a file and see the results.

**Live demo:** https://rishabh-deepfake-detector.streamlit.app/

## For reviewers
- **Try it:** open the live demo and choose **Try a sample**. No installation is needed. A sleeping app may take a while to wake.
- **See the work:** the notebooks show their saved outputs on GitHub. Start with `notebooks/01_image_pipeline.ipynb`.
- **Run it yourself:** follow Setup below on this branch. The model weights are downloaded separately, and the dataset sections need your own copy of Celeb-DF v2.

## Status
- [x] Phase 1: image pipeline
- [x] Phase 2: video pipeline
- [x] Phase 3: Streamlit app
- [x] Phase 4: Celeb-DF v2 evaluation
- [ ] Phase 5: demo and deployment

## Pipeline
**Image:** MTCNN face detection -> square face crop -> EfficientNet-B4 (SBI) -> Real/Fake per face

**Video:** 8 evenly spaced frames -> image pipeline on each -> group faces by person -> mean score per person -> video is Fake if any person is Fake

## Setup (Windows, Python 3.11, NVIDIA GPU)
```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install facenet-pytorch efficientnet_pytorch --no-deps
```

Download the **c23** weights from [SelfBlendedImages](https://github.com/mapooon/SelfBlendedImages) and save them as `models/FFc23.tar`.

Run `notebooks/01_image_pipeline.ipynb`, then `notebooks/02_video_pipeline.ipynb`. The model comparison sections (Phase 1: Section 5, Phase 2: Section 7) and `notebooks/04_evaluation.ipynb` need your own copy of Celeb-DF v2; set its path in the `DATASET` variable.

## Run the app
After setup, from the project folder:
```bash
pip install streamlit
streamlit run app.py
```
Upload a JPG or PNG image or a short MP4, AVI or MOV video, or choose **Try a sample**.

### Features
- **Summary:** verdict, fake score, number of faces or people, and processing time.
- **Compression stress test (images):** scores each face again as JPEG 95, 75 and 50 and warns if the verdict changes. Stable does not mean correct.
- **Grad-CAM heatmaps:** show which areas raised the Fake score. They do not prove where anything was edited.
- **Videos:** sampled frames, face crops, heatmaps and a score timeline.

See `notebooks/05_app_improvements.ipynb` for how the stress test and heatmaps work.

### Result
![Result tab](screenshots/app_result.png)
### Heatmaps
![Heatmaps](screenshots/app_heatmap.png)
### Compression stress test
![Stress test](screenshots/app_stress.png)
### No face
![No face](screenshots/app_noface.png)
### Video
![Video frames](screenshots/app_video.png)
![Video timeline](screenshots/app_timeline.png)

## Deployment
Hosted on Streamlit Community Cloud using `deploy/streamlit_app.py` and `deploy/requirements.txt`. It runs on CPU with an older PyTorch version than the local setup, so speed and scores may differ slightly. The test results below were measured locally. The weights are downloaded from the authors' link when the app first starts. This is a non-commercial student demo.

## Model choices
Selected on 400 faces from 100 Celeb-DF v2 videos outside the official test list.

| Choice | Selected | Compared with |
|---|---|---|
| Face detector | MTCNN | BlazeFace (missed a distant face) |
| Classifier | B4-SBI, video AUC 0.895 | EfficientNet-B0, video AUC 0.344 |
| Crop padding | 0% | 12.5%, 20%, 30% |
| Threshold | 0.75 | 0.05 to 0.95 |

### Video settings
| Choice | Selected | Compared with |
|---|---|---|
| Frames per video | 8 | 16, 32 |
| Score aggregation | Mean | Median, vote |
| Video threshold | 0.65 | 0.05 to 0.95 |

8 frames with mean gave AUC 0.932 (balanced accuracy 0.85). 16 frames gave 0.942 (0.89). We chose 8 by our pre-set rule (fewest frames within 0.01 of the best AUC), which halves processing time.

These are model selection results, not final accuracy.

## Test results
Official Celeb-DF v2 test list (518 videos), with all settings fixed beforehand.

| Metric | Value |
|---|---|
| AUC | 0.907 (95% range 0.880 to 0.931) |
| Balanced accuracy | 82.4% |
| Accuracy | 83.2% (always answering "Fake" gives 65.6%) |
| Real videos wrongly called Fake | 20.2% |
| Fake videos missed | 15.0% |

![Evaluation plots](results/evaluation_plots.png)

See [ACCURACY.md](ACCURACY.md) for details and failure analysis.

## Limitations
- **Compression can hide fakes.** For one fake group image, all 5 faces were flagged as PNG, but none after JPEG quality 50 or MP4 encoding.
- Real faces can be wrongly flagged as Fake, especially in the YouTube-real test videos (25 of 70).
- The multi-person video rule has not been tested on labelled videos.
- A face seen in only one sampled frame is ignored in videos.
- Fully AI-generated faces may not be detected reliably.
- Predictions are not proof that media is authentic or manipulated.

## Future work
- Fine-tune on Celeb-DF training videos and re-evaluate.
- Test on more real-world and compressed videos.

## Credits and terms
- Self-Blended Images (Shiohara and Yamasaki, CVPR 2022): research use; commercial use needs a license.
- [EfficientNet-B0 baseline](https://huggingface.co/Xicor9/efficientnet-b0-ffpp-c23): research and education.
- MTCNN from facenet-pytorch; BlazeFace from MediaPipe.
- Celeb-DF v2 is not included in this repository.

## Sample image sources
| File | Source |
|---|---|
| group.png | AI-generated |
| no_face.png | AI-generated |
| sample_video.mp4 | [Pexels video 8048324](https://www.pexels.com/video/man-talking-while-looking-at-the-camera-8048324/), free license |
