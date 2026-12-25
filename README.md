# Deepfake Detector

Detects faces in an image and predicts whether each one is Real or Fake. Video analysis and a Streamlit app are planned for later phases.

## Status
- [x] Phase 1: image pipeline
- [ ] Phase 2: video pipeline
- [ ] Phase 3: Streamlit app
- [ ] Phase 4: Celeb-DF v2 evaluation
- [ ] Phase 5: demo and deployment

## Pipeline
Image -> MTCNN face detection -> square face crop -> EfficientNet-B4 (SBI) -> Real/Fake per face

## Setup (Windows, Python 3.11, NVIDIA GPU)
```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install facenet-pytorch efficientnet_pytorch --no-deps
```

Download the **c23** weights from [SelfBlendedImages](https://github.com/mapooon/SelfBlendedImages) and save them as `models/FFc23.tar`.

Run `notebooks/01_image_pipeline.ipynb`. Sections 1-4 and 6 use the images in `samples/`. Section 5 needs your own copy of Celeb-DF v2; set its path in the `DATASET` variable.

## Model choices
Selected on 400 faces from 100 Celeb-DF v2 videos outside the official test list.

| Choice | Selected | Compared with |
|---|---|---|
| Face detector | MTCNN | BlazeFace (missed a distant face) |
| Classifier | B4-SBI, video AUC 0.895 | EfficientNet-B0, video AUC 0.344 |
| Crop padding | 0% | 12.5%, 20%, 30% |
| Threshold | 0.75 | 0.05 to 0.95 |

These are model selection results, not final accuracy. The test set evaluation comes in Phase 4.

## Limitations
- Real faces can be wrongly flagged as Fake.
- Fully AI-generated faces may not be detected reliably.
- Predictions are not proof that media is authentic or manipulated.

## Credits and terms
- Self-Blended Images (Shiohara and Yamasaki, CVPR 2022): research use; commercial use needs a license.
- [EfficientNet-B0 baseline](https://huggingface.co/Xicor9/efficientnet-b0-ffpp-c23): research and education.
- MTCNN from facenet-pytorch; BlazeFace from MediaPipe.
- Celeb-DF v2 is not included in this repository.


