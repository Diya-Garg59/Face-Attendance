import cv2
import numpy as np
import os
import pickle

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

faces = []
labels = []
label_map = {}
current_id = 0

dataset_path = "dataset"

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue

    label_map[current_id] = person_name
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        faces.append(gray)
        labels.append(current_id)
    
    current_id += 1

recognizer.train(faces, np.array(labels))
recognizer.write("trainer.yml")

with open("labels.pickle", "wb") as f:
    pickle.dump(label_map, f)

print("[DONE] Training completed and model saved!")
