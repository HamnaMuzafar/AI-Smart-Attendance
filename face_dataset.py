import cv2
import os
import time

cam = cv2.VideoCapture(0)
time.sleep(2)  # IMPORTANT: wait for camera to initialize

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

student_id = input("Enter Student ID: ")
student_name = input("Enter Student Name: ")

count = 0
path = f"dataset/{student_name}_{student_id}"
os.makedirs(path, exist_ok=True)

print("Camera starting... Press Q to quit")

while True:
    ret, img = cam.read()

    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        cv2.imwrite(
            f"{path}/User.{student_id}.{count}.jpg",
            gray[y:y+h, x:x+w]
        )
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow("Face Dataset Collection", img)

    key = cv2.waitKey(30) & 0xff
    if key == ord('q') or count >= 40:
        break

cam.release()
cv2.destroyAllWindows()
print("Dataset collection completed successfully!")
