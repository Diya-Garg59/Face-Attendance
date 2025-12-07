import cv2
import os
import time

person_name = input("Enter person name (e.g., person1): ")
path = "dataset/" + person_name
os.makedirs(path, exist_ok=True)

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
print("[INFO] Get ready! Showing image on phone. Capturing 50 images...")

time.sleep(3)  # 3 seconds to position the phone

while count < 50:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y+h, x:x+w]
        cv2.imwrite(f"{path}/{count}.jpg", face_img)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.putText(frame, f"Images Captured: {count}/50", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Collecting Images", frame)

    if cv2.waitKey(1) == 27:  # ESC to quit early
        break

cap.release()
cv2.destroyAllWindows()
print(f"[DONE] Collected {count} images for {person_name}")
