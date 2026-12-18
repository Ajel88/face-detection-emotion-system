# Intelligent Face Detection and Analysis System

A real-time face detection and analysis pipeline: adaptive image preprocessing, YOLOv8 face detection, a seven-class facial-expression classifier and voice-controlled interaction inside a Streamlit interface.

Course project for *Digital Image Understanding and Intelligent Technology* (Spring 2026), Yunnan University, School of Software and Artificial Intelligence.

## Pipeline

1. Preprocessing front end: measures mean luminance and Laplacian variance, diagnoses degradation (low light, overexposure, blur, noise, fog) and applies targeted corrections (gamma, CLAHE in CIE LAB, denoising) only when the image needs them.
2. Face detection: a YOLOv8 single-stage detector trained on a custom YOLO-format face dataset (built with `convert_to_yolo.py`), compared with RetinaFace and MTCNN on accuracy and latency.
3. Facial-expression classification: a CNN classifier over seven expression classes (`models/model.pt`).
4. Interaction: Streamlit app with webcam and video input (`streamlit-webrtc`) and voice commands through `SpeechRecognition`.

## Results

- The adaptive preprocessing triage was stress-tested with synthetic degradations (fog, low light, noise, blur); selected evaluation figures are in `figures/`.
- YOLOv8 was chosen for its sub-15 ms inference footprint (architecture comparison in the report).

## Files

- `app.py` — Streamlit application.
- `detection.py`, `emotion.py`, `preprocessing.py` — detection, classification and preprocessing modules.
- `convert_to_yolo.py` — converts the face dataset to YOLO format.
- `stage1/preprocessing_pipeline.py` — standalone Stage 1 preprocessing pipeline.
- `tests/` — microphone and detector smoke tests.
- `report/` — full report (DOCX) and presentation (PPTX).
- `figures/` — selected evaluation figures.

## How to run

```
pip install -r requirements.txt
streamlit run app.py
```

The face dataset, the trained weights (`*.pt`) and the YOLO training data are not committed. `detection.py` falls back to the base `yolov8n.pt` weights, which ultralytics downloads on first use.

Author: Mugdho Ananda Rabidas