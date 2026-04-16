import os
import pickle

from utils import extract_face, get_embedding

dataset_dir = "dataset/"
embeddings = []
names = []
image_paths = []

for person in os.listdir(dataset_dir):
    person_dir = os.path.join(dataset_dir, person)

    for file in os.listdir(person_dir):
        path = os.path.join(person_dir, file)

        try:
            face = extract_face(path)
            embedding = get_embedding(face)

            embeddings.append(embedding)
            names.append(person)
            image_paths.append(path)

            print(f"Processed: {path}")

        except Exception as exc:
            print(f"Skipped: {path} ({exc})")

with open("embeddings.pkl", "wb") as f:
    pickle.dump((embeddings, names, image_paths), f)

print(f"Total processed: {len(embeddings)}")
print("✅ Embeddings saved with image paths!")