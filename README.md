# Face Recognition Based Attendance System

A simple attendance system built with Python and OpenCV. It detects faces using Haar Cascade, recognises them using the LBPH algorithm, and saves attendance in a CSV file.

## Setup

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## How to use

1. `python capture.py` : capture 50 face photos of a person (run once per person)
2. `python train.py` : train the model
3. `python recognize.py` : start live recognition and mark attendance

Press `q` to close the camera window.

## Note

The `dataset/` folder, trained model and attendance file are not uploaded for privacy reasons. Capture your own data using `capture.py`.