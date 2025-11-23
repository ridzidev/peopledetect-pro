## 📸 Screenshots

![PeopleDetect Pro Dashboard](dashboard_preview.png)

# Simple Python Web People Detection

This project is a simple Python web application that uses OpenCV to detect faces from a webcam video stream and counts detected faces per frame.

## Features

- Live video streaming from webcam.
- Face detection using OpenCV Haar cascades.
- Heuristic expression (Happy or Neutral) and age approximation.
- Display number of faces detected in the current frame.

## Installation

1. Clone the repository:
```
git clone <repository_url>
cd <repository_dir>
```

2. Create and activate a Python virtual environment (recommended):
```
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```
pip install flask opencv-python
```

## Usage

Run the Flask app:
```
python app.py
```

Open your browser and navigate to:
```
http://localhost:5000
```

You will see the live video stream and the number of currently detected faces.

## Notes

- This is a basic implementation without unique face tracking.
- Webcam should be connected and accessible.
- This project can be extended with advanced face recognition and unique visitor counting.

## License

This project is open source and available under the MIT License.
