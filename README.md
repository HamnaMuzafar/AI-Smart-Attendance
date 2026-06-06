# AI Smart Attendance System

A face recognition-based attendance management system developed using Python and OpenCV.

## Features

* Capture student face images
* Train an LBPH face recognition model
* Automatically mark attendance
* Store attendance records in CSV format
* Manage student datasets

## Technologies Used

* Python
* OpenCV (opencv-contrib-python)
* NumPy
* Pandas
* Pillow

## Project Structure

```
AI-Smart-Attendance-System/
│
├── main.py
├── face_dataset.py
├── train_model.py
├── recognize_attendance.py
├── README.md
├── requirements.txt
│
├── dataset/
├── trainer/
├── attendance/
└── students/
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```
## Future Enhancements

* Integrate a database such as MySQL or SQLite for attendance storage.
* Develop a web-based interface using Flask or Django.
* Replace LBPH with deep learning-based face recognition models for higher accuracy.
* Add real-time attendance reports and analytics.
* Implement email notifications for attendance records.
* Support multiple classrooms and subjects.
* Add user authentication for administrators.

## Author

Hamna Muzafar
