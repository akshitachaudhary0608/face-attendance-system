import cv2, os, json
import numpy as np

faces, labels, names = [], [], {}
label = 0

for folder in sorted(os.listdir("dataset")):
    path = os.path.join("dataset", folder)
    if not os.path.isdir(path):
        continue
    names[label] = folder
    for img in os.listdir(path):
        image = cv2.imread(os.path.join(path, img), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        faces.append(image)
        labels.append(label)
    label += 1

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))
recognizer.write("model.yml")
json.dump(names, open("names.json", "w"))
print("Training complete!", len(names), "persons,", len(faces), "images")