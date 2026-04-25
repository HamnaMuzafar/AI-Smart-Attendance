import pandas as pd
from datetime import datetime

data = {
    "ID": [1],
    "Name": ["Hamna"],
    "Date": [datetime.now().strftime("%Y-%m-%d")],
    "Time": [datetime.now().strftime("%H:%M:%S")],
    "Status": ["Present"]
}

df = pd.DataFrame(data)
df.to_csv("attendance/attendance.csv", index=False)

print("Attendance marked successfully!")
