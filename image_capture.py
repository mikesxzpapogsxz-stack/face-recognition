import cv2
import os

def capture_images(person_name, save_dir="dataset", camera_index=0):
    """
    Capture face images for a given person.
    Press SPACE to save a photo, press Q to quit.
    """
    # Create the person's directory
    person_dir = os.path.join(save_dir, person_name)
    os.makedirs(person_dir, exist_ok=True)

    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise IOError("Failed to load Haar Cascade. Make sure 'haarcascade_frontalface_default.xml' is in the same folder.")

    # Open webcam
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print(f"[INFO] Capturing images for '{person_name}'.")
    print("Press SPACE to capture, or Q to quit.")

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        # Draw rectangles around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(frame, f"Capturing for: {person_name}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Capture Images", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # SPACE pressed
            # Save only if a face was detected
            if len(faces) > 0:
                (x, y, w, h) = faces[0]
                face_crop = frame[y:y + h, x:x + w]
                count += 1
                file_path = os.path.join(person_dir, f"{person_name}_{count}.jpg")
                cv2.imwrite(file_path, face_crop)
                print(f"Saved {file_path}")
            else:
                print("No face detected. Try again.")
        elif key == ord('q'):  # Q pressed
            print("Quitting capture.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Total images saved: {count}")
    print(f"[INFO] Images stored in: {person_dir}")


if __name__ == "__main__":
    # You can change this name or make it dynamic (input)
    person_name = input("Enter the person's name: ").strip()
    if person_name == "":
        print("Name cannot be empty.")
    else:
        capture_images(person_name)
