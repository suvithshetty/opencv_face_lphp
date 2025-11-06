import os
import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()

def get_images_and_labels(dataset_path):
    image_paths = []
    labels = []
    label_map = {}
    current_id = 0

    for person in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person)
        if not os.path.isdir(person_path):
            continue

        if person not in label_map:
            label_map[person] = current_id
            current_id += 1

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
            for (x, y, w, h) in faces:
                roi = img[y:y+h, x:x+w]
                image_paths.append(roi)
                labels.append(label_map[person])

    return image_paths, np.array(labels), label_map

faces, labels, label_map = get_images_and_labels("dataset")
recognizer.train(faces, labels)
recognizer.save("trainer.yml")

with open("labels.txt", "w") as f:
    for name, id in label_map.items():
        f.write(f"{id},{name}\n")

print("Training complete.")
