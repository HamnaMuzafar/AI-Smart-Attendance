import cv2
import numpy as np
from PIL import Image
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def get_images_and_labels(path):
    face_samples = []
    ids = []

    for folder in os.listdir(path):
        folder_path = os.path.join(path, folder)
        for file in os.listdir(folder_path):
            image_path = os.path.join(folder_path, file)

            gray_img = Image.open(image_path).convert("L")
            img_np = np.array(gray_img, "uint8")

            id = int(file.split(".")[1])
            faces = detector.detectMultiScale(img_np)

            for (x, y, w, h) in faces:
                face_samples.append(img_np[y:y+h, x:x+w])
                ids.append(id)

    return face_samples, ids

faces, ids = get_images_and_labels("dataset")
recognizer.train(faces, np.array(ids))
recognizer.save("trainer/trainer.yml")

print("LBPH model trained successfully!")
