import cv2
import os
import numpy as np

# Path to Haar cascade (ensure this file exists)
CASCADE_PATH = 'haarcascade_frontalface_default.xml'
DATASET_PATH = 'dataset'      # folder containing subfolders for each person
TRAINER_FILE = 'trainer.yml'  # where the trained model will be saved

# Ensure we have the face cascade
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise IOError(f"Failed to load cascade classifier from '{CASCADE_PATH}'. "
                  "Make sure the file exists and path is correct.")

# Try to create an LBPH recognizer (requires opencv-contrib-python)
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
except Exception as e:
    raise ImportError("Failed to create LBPH recognizer. "
                      "Install 'opencv-contrib-python' (pip install opencv-contrib-python).") from e

def prepare_training_data(data_folder_path):
    """
    Read images from dataset folder. Each subfolder is a label (person's name).
    Returns lists: faces (grayscale face images), labels (integer ids), and label2name dict.
    """
    faces = []
    labels = []
    label2name = {}
    name2label = {}
    current_label = 0

    for name in os.listdir(data_folder_path):
        person_folder = os.path.join(data_folder_path, name)
        if not os.path.isdir(person_folder):
            continue

        # map name -> numeric label
        if name in name2label:
            label = name2label[name]
        else:
            label = current_label
            name2label[name] = label
            label2name[label] = name
            current_label += 1

        # iterate image files
        for filename in os.listdir(person_folder):
            filepath = os.path.join(person_folder, filename)
            # basic check for image file extensions
            if not any(filename.lower().endswith(ext) for ext in ('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            img = cv2.imread(filepath)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # detect faces in the image (we'll use the largest detection)
            detections = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            if len(detections) == 0:
                # if no face detected, skip this image
                continue

            # pick the largest face (in case there are multiple)
            x, y, w, h = max(detections, key=lambda rect: rect[2] * rect[3])
            face_roi = gray[y:y + h, x:x + w]
            # normalize face size for recognizer
            face_resized = cv2.resize(face_roi, (200, 200))
            faces.append(face_resized)
            labels.append(label)

    return faces, labels, label2name

# Train if trainer file doesn't exist, otherwise load it
if not os.path.exists(TRAINER_FILE):
    print("Training recognizer from dataset...")
    faces, labels, label2name = prepare_training_data(DATASET_PATH)
    if len(faces) == 0:
        raise RuntimeError("No faces found in dataset. Make sure images contain detectable faces.")
    recognizer.train(faces, np.array(labels))
    recognizer.write(TRAINER_FILE)
    print(f"Training completed. Trained on {len(label2name)} people, saved to '{TRAINER_FILE}'.")
else:
    # load model and attempt to rebuild label2name mapping from dataset folders
    recognizer.read(TRAINER_FILE)
    label2name = {}
    # Rebuild label mapping deterministically by folder iteration order
    # (Note: this assumes you didn't change folder names/labels between training and now)
    current_label = 0
    for name in os.listdir(DATASET_PATH):
        person_folder = os.path.join(DATASET_PATH, name)
        if not os.path.isdir(person_folder):
            continue
        label2name[current_label] = name
        current_label += 1
    print(f"Loaded trainer from '{TRAINER_FILE}'. Recognizer ready.")

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

font = cv2.FONT_HERSHEY_SIMPLEX

print("Press 'q' to quit.")
while True:
    ret, img = cap.read()
    if not ret:
        print("Failed to capture frame")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        # get face ROI and resize to training size
        face_roi = gray[y:y + h, x:x + w]
        try:
            face_resized = cv2.resize(face_roi, (200, 200))
        except Exception:
            continue

        # recognizer returns (label, confidence). For LBPH lower confidence is better.
        label, confidence = recognizer.predict(face_resized)
        name = label2name.get(label, "Unknown")

        # You can choose a confidence threshold to decide when to show "Unknown"
        # For LBPH typical values vary — test with your images. Lower is better (0 is perfect).
        CONFIDENCE_THRESHOLD = 0  # try e.g. 50-80; tune per your dataset

        if confidence > CONFIDENCE_THRESHOLD:
            display_text = f"Unknown ({int(confidence)})"
        else:


        # Draw rectangle and put text
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(img, display_text, (x, y - 10), font, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Face Recognition", img)
    # single waitKey call; press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# cleanup
cap.release()
cv2.destroyAllWindows()
