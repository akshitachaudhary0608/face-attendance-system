import cv2, json, csv, os
from datetime import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("model.yml")
names = json.load(open("names.json"))

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

FILE = "attendance.csv"
if not os.path.exists(FILE):
    with open(FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Roll", "Name", "Date", "Time"])

marked = set()
today = datetime.now().strftime("%Y-%m-%d")

# aaj ki already marked attendance load karo
with open(FILE) as f:
    for row in csv.DictReader(f):
        if row["Date"] == today:
            marked.add(row["Roll"])

def mark(person):
    roll, name = person.split("_", 1)
    if roll in marked:
        return
    marked.add(roll)
    now = datetime.now()
    with open(FILE, "a", newline="") as f:
        csv.writer(f).writerow(
            [roll, name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")]
        )
    print("Attendance marked:", name)

cam = cv2.VideoCapture(0)
while True:
    ok, frame = cam.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        m = int(0.15 * w)
        face = cv2.resize(gray[y+m:y+h-m, x+m:x+w-m], (200, 200))
        face = cv2.equalizeHist(face)
        label, conf = recognizer.predict(face)
        if conf < 70:
            person = names[str(label)]
            text = person.split("_", 1)[1] + f" {conf:.0f}"
            color = (0, 255, 0)
            mark(person)
        else:
            text, color = "Unknown", (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Attendance - q dabao band karne ke liye", frame)
    if cv2.waitKey(1) == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()