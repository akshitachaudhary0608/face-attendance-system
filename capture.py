import cv2, os

name = input("Naam: ").strip()
roll = input("Roll no: ").strip()
folder = f"dataset/{roll}_{name}"
os.makedirs(folder, exist_ok=True)

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
cam = cv2.VideoCapture(0)
count = 0

while True:
    ok, frame = cam.read()
    if not ok:
        print("Camera nahi khul raha, permission check karo")
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        m = int(0.15 * w)
        face = cv2.resize(gray[y+m:y+h-m, x+m:x+w-m], (200, 200))
        face = cv2.equalizeHist(face)
        cv2.imwrite(f"{folder}/{count}.jpg", face)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(frame, f"Captured: {count}/50", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Capture - q dabao band karne ke liye", frame)

    if cv2.waitKey(100) == ord("q") or count >= 50:
        break

cam.release()
cv2.destroyAllWindows()
print("Done! Photos saved in", folder)