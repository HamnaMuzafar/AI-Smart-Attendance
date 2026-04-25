import cv2
import os
import numpy as np
from PIL import Image
import pandas as pd
from datetime import datetime
import time
import shutil

# keeps track of students already marked in this session
marked_students = set()

# Paths
DATASET_PATH = "dataset"
TRAINER_PATH = "trainer/trainer.yml"
ATTENDANCE_PATH = "attendance/attendance.csv"

# LBPH Recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

if os.path.exists(TRAINER_PATH):
    recognizer.read(TRAINER_PATH)

# 1️⃣ Capture face images
def add_student():
    sid = input("Enter Student ID: ")
    name = input("Enter Student Name: ")

    # Save mapping in a CSV to correctly identify students
    os.makedirs("students", exist_ok=True)
    mapping_file = "students/students.csv"
    if os.path.exists(mapping_file):
        df_mapping = pd.read_csv(mapping_file)
    else:
        df_mapping = pd.DataFrame(columns=["ID", "Name"])
    if sid not in df_mapping["ID"].astype(str).values:
        df_mapping = pd.concat([df_mapping, pd.DataFrame({"ID":[sid], "Name":[name]})], ignore_index=True)
        df_mapping.to_csv(mapping_file, index=False)

    folder = os.path.join(DATASET_PATH, f"{name}_{sid}")
    os.makedirs(folder, exist_ok=True)

    cam = cv2.VideoCapture(0)
    time.sleep(2)  # wait for camera

    count = 0
    print("Starting camera. Press 'q' to quit after capturing ~50 images.")

    while True:
        ret, img = cam.read()
        if not ret:
            print("Failed to grab frame")
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(100,100))

        for (x, y, w, h) in faces:
            count += 1
            cv2.imwrite(f"{folder}/User.{sid}.{count}.jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(img, (x, y), (x+w, y+h), (255,0,0), 2)

        cv2.imshow("Capturing Faces", img)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or count >= 50:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"Dataset collection completed! {count} images saved in {folder}")


# 2️⃣ Train LBPH Model
def train_model():
    faces, ids = [], []

    # Go through all dataset folders
    for folder in os.listdir(DATASET_PATH):
        folder_path = os.path.join(DATASET_PATH, folder)
        if not os.path.isdir(folder_path):
            continue

        for file in os.listdir(folder_path):
            if file.endswith(".jpg") or file.endswith(".png"):
                img_path = os.path.join(folder_path, file)
                gray_img = Image.open(img_path).convert("L")
                img_np = np.array(gray_img, "uint8")

                # Extract ID from filename
                try:
                    id = int(file.split(".")[1])
                except:
                    print(f"Skipping file {file}, can't get ID")
                    continue

                faces_detected = detector.detectMultiScale(img_np, scaleFactor=1.2, minNeighbors=5, minSize=(100,100))
                for (x, y, w, h) in faces_detected:
                    faces.append(img_np[y:y+h, x:x+w])
                    ids.append(id)

    if len(faces) == 0:
        print("No faces found! Please add students first.")
        return

    recognizer.train(faces, np.array(ids))
    os.makedirs("trainer", exist_ok=True)
    recognizer.save(TRAINER_PATH)
    print("LBPH model trained successfully with", len(set(ids)), "students!")


# 3️⃣ Recognize & mark attendance (live camera loop)
def mark_attendance():
    cam = cv2.VideoCapture(0)
    time.sleep(2)

    print("Marking attendance... Press Q to stop")

    while True:
        ret, img = cam.read()
        if not ret:
            print("Camera error")
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(100, 100)
        )

        for (x, y, w, h) in faces:
            id_predicted, conf = recognizer.predict(gray[y:y+h, x:x+w])

            # ✅ CONFIDENCE CHECK (MOST IMPORTANT)
            if conf < 60:   # STRICT threshold
                if id_predicted not in marked_students:
                    # Fetch actual name from mapping CSV
                    mapping_file = "students/students.csv"
                    if os.path.exists(mapping_file):
                        df_mapping = pd.read_csv(mapping_file)
                        student_row = df_mapping[df_mapping["ID"].astype(str) == str(id_predicted)]
                        if not student_row.empty:
                            name = student_row.iloc[0]["Name"]
                        else:
                            name = f"Student_{id_predicted}"
                    else:
                        name = f"Student_{id_predicted}"

                    # Write attendance ONCE
                    data = {
                        "ID": [id_predicted],
                        "Name": [name],
                        "Date": [datetime.now().strftime("%Y-%m-%d")],
                        "Time": [datetime.now().strftime("%H:%M:%S")],
                        "Status": ["Present"]
                    }

                    df = pd.DataFrame(data)
                    os.makedirs("attendance", exist_ok=True)

                    if os.path.exists(ATTENDANCE_PATH):
                        df.to_csv(ATTENDANCE_PATH, mode="a", header=False, index=False)
                    else:
                        df.to_csv(ATTENDANCE_PATH, index=False)

                    marked_students.add(id_predicted)
                    print(f"Attendance marked for {name}")

                label = f"{id_predicted} ({int(conf)})"
                color = (0, 255, 0)

            else:
                # ❌ UNKNOWN FACE → NO CSV WRITE
                label = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Attendance System", img)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("Attendance session ended")


# 4️⃣ Delete a student dataset
def delete_student():
    student_id = input("Enter Student ID to delete: ")
    found = False

    for folder in os.listdir(DATASET_PATH):
        if folder.endswith(f"_{student_id}"):
            folder_path = os.path.join(DATASET_PATH, folder)
            confirm = input(f"Are you sure you want to delete {folder_path}? (y/n): ")
            if confirm.lower() == 'y':
                shutil.rmtree(folder_path)
                print(f"Deleted dataset for {folder}")
            found = True
            break

    if not found:
        print(f"No dataset found for Student ID {student_id}")


# ===== Menu frontend =====
while True:
    print("\n=== AI SMART ATTENDANCE SYSTEM ===")
    print("1. Add New Student (Capture Faces)")
    print("2. Train Model")
    print("3. Mark Attendance")
    print("4. Delete Student Dataset")
    print("5. Exit")  # changed from 4 to 5

    choice = input("Enter choice: ")

    if choice == "1":
        add_student()
    elif choice == "2":
        train_model()
    elif choice == "3":
        mark_attendance()
    elif choice == "4":
        delete_student()
    elif choice == "5":
        print("Exiting system.")
        break
    else:
        print("Invalid choice, try again.")

