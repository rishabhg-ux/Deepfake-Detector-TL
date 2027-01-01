# Deepfake Detector: Project Documentation

## 1. What it does
Takes an image or short video, finds the faces, and gives each one a **fake score** from 0% (leans Real) to 100% (leans Fake). The score is a model output, not a proven probability.

Live demo: https://rishabh-deepfake-detector.streamlit.app/

## 2. Workflow
**Image:** load -> MTCNN finds faces -> square crop -> resize to 380 x 380, values 0 to 1 -> EfficientNet-B4 -> fake score -> Real or Fake

**Video:** 8 evenly spaced frames -> the image steps on each -> group detections by person (position and size) -> average each person's scores -> video is Fake if any person is Fake

## 3. Tools
| Tool | Use |
|---|---|
| OpenCV | Reading video, cropping, drawing boxes, JPEG compression |
| MTCNN (facenet-pytorch) | Face detection in three stages: propose, refine, finalise |
| MediaPipe BlazeFace | Compared with MTCNN only |
| PyTorch | Running the models |
| EfficientNet-B4 | Real/Fake classifier |
| Streamlit | Web app and hosting |
| scikit-learn, Matplotlib | Metrics and graphs |

## 4. The model
EfficientNet-B4 is a convolutional neural network. We use weights published by the authors of **Self-Blended Images (SBI)**. They made training fakes by blending a real face with an altered copy of itself, so the model learns to spot blending traces instead of one particular fake generator. We did **not** train or fine-tune the model.

## 5. Choices and evidence
| Choice | Value | Why |
|---|---|---|
| Face detector | MTCNN | Found 7 of 7 sample faces; short-range BlazeFace found 6 and was faster |
| Detection confidence | 0.90 | No count errors from 0.30 to 0.95, so a cautious value was picked |
| Classifier | B4-SBI | Video AUC 0.895, against 0.344 for the EfficientNet-B0 baseline |
| Crop padding | 0% | AUC 0.895 (12.5% gave 0.894) |
| Image threshold | 0.75 | Best balanced accuracy on the selection videos (0.83) |
| Frames per video | 8 | AUC 0.932, within 0.01 of 16 frames (0.942), in half the time |
| Aggregation | Mean | Highest AUC compared with median and voting |
| Video threshold | 0.65 | Best balanced accuracy for 8 frames with mean |
| Minimum sightings | 2 frames | Removes one-off false detections |

All model and threshold choices used 100 Celeb-DF v2 videos that are **not** in the official test list.

## 6. Extra features
- **Compression stress test (images):** rescores the same face boxes as JPEG 95, 75 and 50. "Unstable" means the verdict changed. Stable does not mean correct.
- **Grad-CAM:** uses gradients at the last convolutional layer to show which regions raised the fake score. It does not prove where an image was edited.

## 7. Test results (518 official test videos)
| Metric | Value | Meaning |
|---|---|---|
| AUC | 0.907 | How well fakes are ranked above real videos (0.5 is guessing) |
| Balanced accuracy | 82.4% | Average of the success rates on real and on fake videos |
| Accuracy | 83.2% | Always answering "Fake" would give 65.6% |
| False positive rate | 20.2% | Real videos called Fake |
| Missed fake rate | 15.0% | Fake videos called Real |

## 8. Limitations
- Real YouTube videos were often flagged: 25 of 70. The cause is unknown.
- Compression can hide fakes (seen on one AI-generated group image).
- Fully AI-generated faces may be missed, since SBI targets blending traces.
- Scores for one person can vary a lot between frames.
- The multi-person video rule was not tested on labelled videos.
- Only one dataset was used for testing.
- The cloud app runs on CPU with an older PyTorch; the metrics were measured locally.

## 9. Likely mentor questions
**Why not train your own model?** The project allows pretrained models, and the focus was a well-tested pipeline.

**Why keep the test videos separate?** Choosing settings on test data would make the result look better than it is.

**Why is AUC reported?** It does not depend on one threshold, and the test set has more fakes than real videos.

**Why did you not compare ResNet or VGG?** We compared ready-trained deepfake detectors. ResNet and VGG were not tested.

**Did the B0 model really score below 0.5?** Yes. It ranked real videos as more fake than fake ones. The cause was not established, and reversing its scores would still not beat B4.

**What would you do next?** Fine-tune on training videos, test on more real-world and compressed media, and investigate the YouTube false positives.

## 10. Repository map
| Path | Contents |
|---|---|
| `detector.py`, `video.py` | Image and video pipelines |
| `explain.py` | Stress test and Grad-CAM |
| `app.py`, `deploy/` | Web app and cloud setup |
| `notebooks/01` to `06` | Experiments, decisions and results |
| `results/`, `ACCURACY.md` | Test predictions and analysis |
