from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import base64
import time
import threading
import face_recognition
# optional: use DeepFace for age/gender/emotion if available
try:
    from deepface import DeepFace
    deepface_available = True
except Exception:
    DeepFace = None
    deepface_available = False

app = Flask(__name__)

# unique_faces: list of dicts: {'emb': np.array, 'img': np.ndarray (64x64 BGR), 'age': int|None, 'gender': str|None, 'emotion': str|None}
unique_faces = []
last_frame_detected = []  # list of dicts for the most recent processed frame: {'emb':..., 'bbox':(...)}
app_start_time = time.time()
lock = threading.Lock()

def face_to_base64(face_img):
    _, buffer = cv2.imencode('.jpg', face_img)
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
    return jpg_as_text

def cosine_distance(a, b):
    # assume float arrays
    la = np.linalg.norm(a)
    lb = np.linalg.norm(b)
    if la == 0 or lb == 0:
        return 1.0
    # compute dot on min length
    minlen = min(len(a), len(b))
    da = a[:minlen]
    db = b[:minlen]
    dot = float(np.dot(da, db))
    # clip due to numeric
    dot = max(min(dot, 1.0), -1.0)
    return 1.0 - dot


def is_unique(new_embedding, unique_faces_list, threshold=0.4):
    # use cosine distance on normalized embeddings when possible
    for u in unique_faces_list:
        emb = u['emb']
        try:
            dist = cosine_distance(emb, new_embedding)
        except Exception:
            try:
                dist = np.linalg.norm(emb[:min(len(emb), len(new_embedding))] - new_embedding[:min(len(emb), len(new_embedding))])
            except Exception:
                continue
        if dist < threshold:
            return False
    return True

def clamp(val, min_val, max_val):
    return max(min(val, max_val), min_val)

def generate_frames():
    global unique_faces
    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        print("Error: Cannot open webcam")
        yield b""
        return

    process_every_n_frames = 3
    frame_count = 0
    current_face_locations = []
    current_face_encodings = []

    while True:
        try:
            ret, frame = video_capture.read()
            if not ret:
                print("Failed to grab frame")
                break

            frame_count += 1
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small_frame = small_frame[:, :, ::-1]

            if frame_count % process_every_n_frames == 0:
                # detect faces on the smaller rgb frame
                current_face_locations = face_recognition.face_locations(rgb_small_frame)

                # reset last frame detected list
                with lock:
                    last_frame_detected.clear()

                # For robustness (avoid dlib/face_recognition internal errors), create a simple
                # embedding from the face image using OpenCV (grayscale resized flattened vector).
                with lock:
                    for location in current_face_locations:
                        top, right, bottom, left = location
                        # scale back up to original frame size
                        top *= 2; right *= 2; bottom *= 2; left *= 2
                        top_c = clamp(top, 0, frame.shape[0])
                        left_c = clamp(left, 0, frame.shape[1])
                        bottom_c = clamp(bottom, 0, frame.shape[0])
                        right_c = clamp(right, 0, frame.shape[1])

                        if bottom_c <= top_c or right_c <= left_c:
                            print(f"Warning: Invalid face coordinates after clamping: top:{top_c}, bottom:{bottom_c}, left:{left_c}, right:{right_c}")
                            continue

                        face_img = frame[top_c:bottom_c, left_c:right_c]
                        if face_img is None or face_img.size == 0:
                            print("Warning: Extracted face_img has zero size after slicing")
                            continue

                        # create a small thumbnail (kept for display) and an embedding for uniqueness
                        try:
                            face_resized = cv2.resize(face_img, (64, 64))
                        except Exception as e:
                            print(f"Warning: resize failed: {e}")
                            continue

                        # Try to compute a robust face embedding using face_recognition
                        emb = None
                        try:
                            # face_recognition expects RGB images
                            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                            encs = face_recognition.face_encodings(face_rgb)
                            if encs and len(encs) > 0:
                                emb = np.array(encs[0], dtype=np.float32)
                                emb_norm = np.linalg.norm(emb)
                                if emb_norm > 0:
                                    emb = emb / emb_norm
                        except Exception as e:
                            # fall back to OpenCV grayscale embedding
                            emb = None

                        if emb is None:
                            gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
                            emb = gray.flatten().astype(np.float32)
                            norm = np.linalg.norm(emb)
                            if norm > 0:
                                emb = emb / norm

                        # estimate attributes via DeepFace if available (may be slow)
                        attrs = {'age': None, 'gender': None, 'emotion': None}
                        if deepface_available:
                            try:
                                # DeepFace.analyze expects RGB
                                analysis = DeepFace.analyze(face_rgb, actions=['age', 'gender', 'emotion'], enforce_detection=False)
                                attrs['age'] = int(analysis.get('age')) if analysis.get('age') is not None else None
                                gender = analysis.get('gender')
                                attrs['gender'] = gender if gender is not None else None
                                # pick top emotion
                                emotion = None
                                if 'dominant_emotion' in analysis:
                                    emotion = analysis.get('dominant_emotion')
                                attrs['emotion'] = emotion
                            except Exception as e:
                                # ignore analysis errors
                                pass

                        # matching threshold: if using 128-d face_recognition embeddings use ~0.6, else relaxed
                        # store current frame detected embedding for debugging
                        last_frame_detected.append({'emb': emb, 'bbox': (top_c, right_c, bottom_c, left_c)})

                        # matching threshold: use cosine thresholds; tuned values: 0.4 for 128-d, 0.35 for fallback
                        thr = 0.4 if emb.shape[0] == 128 else 0.35
                        if is_unique(emb, unique_faces, threshold=thr):
                            if len(unique_faces) < 50:
                                unique_faces.append({'emb': emb, 'img': face_resized, 'age': attrs['age'], 'gender': attrs['gender'], 'emotion': attrs['emotion']})

            # draw bounding boxes and labels for all detected faces every frame
            with lock:
                for location in current_face_locations:
                    top, right, bottom, left = location
                    top *= 2; right *= 2; bottom *= 2; left *= 2
                    top_c = clamp(top, 0, frame.shape[0])
                    left_c = clamp(left, 0, frame.shape[1])
                    bottom_c = clamp(bottom, 0, frame.shape[0])
                    right_c = clamp(right, 0, frame.shape[1])

                    cv2.rectangle(frame, (left_c, top_c), (right_c, bottom_c), (255, 0, 0), 2)
                    # ensure label is readable: draw a filled rectangle background then text
                    label = 'Exp: Neutral, Age: Adult'
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.5
                    thickness = 1
                    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                    rect_top = max(top_c - text_h - 8, 0)
                    rect_left = left_c
                    rect_right = min(left_c + text_w + 6, frame.shape[1])
                    rect_bottom = top_c
                    cv2.rectangle(frame, (rect_left, rect_top), (rect_right, rect_bottom), (0,0,0), -1)
                    cv2.putText(frame, label, (left_c + 2, top_c - 4), font, font_scale, (255,255,255), thickness, cv2.LINE_AA)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame_out = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_out + b'\r\n')
        except Exception as e:
            print(f"Error during frame processing: {e}")
            continue

def face_count():
    with lock:
        return len(unique_faces)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/count')
def count():
    return jsonify({'count': face_count()})

@app.route('/unique_faces')
def unique_faces_api():
    with lock:
        faces = []
        for uf in unique_faces:
            faces.append({
                'image': face_to_base64(uf['img']),
                'age': uf.get('age'),
                'gender': uf.get('gender'),
                'emotion': uf.get('emotion')
            })
    return jsonify({'faces': faces})

@app.route('/uptime')
def uptime():
    elapsed = int(time.time() - app_start_time)
    return jsonify({'uptime_seconds': elapsed})


@app.route('/debug_matches')
def debug_matches():
    # returns distances between last detected embeddings and stored unique faces
    with lock:
        res = []
        for i, det in enumerate(last_frame_detected):
            row = {'det_index': i, 'bbox': det.get('bbox'), 'dists': []}
            for j, uf in enumerate(unique_faces):
                try:
                    d = cosine_distance(det['emb'], uf['emb'])
                except Exception:
                    d = None
                row['dists'].append({'unique_index': j, 'dist': d})
            # determine matched index (first with distance < threshold)
            matched = -1
            for d in row['dists']:
                if d['dist'] is not None and d['dist'] < 0.4:
                    matched = d['unique_index']
                    break
            row['matched'] = matched
            res.append(row)
    return jsonify({'matches': res, 'unique_count': len(unique_faces)})

if __name__=="__main__":
    app.run(debug=True, host='0.0.0.0')
