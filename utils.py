import numpy as np
from keras_facenet import FaceNet
from mtcnn.mtcnn import MTCNN
from PIL import Image

detector = MTCNN()
embedder = None
CACHE_DIR = "model/.keras-facenet"


def _get_embedder():
    global embedder
    if embedder is None:
        embedder = FaceNet(cache_folder=CACHE_DIR)
    return embedder


def extract_face(filename, size=(160, 160)):
    image = Image.open(filename).convert("RGB")
    pixels = np.asarray(image)
    results = detector.detect_faces(pixels)
    if not results:
        raise ValueError(f"No face detected in image: {filename}")

    x1, y1, width, height = results[0]["box"]
    x1, y1 = abs(x1), abs(y1)
    face = pixels[y1 : y1 + height, x1 : x1 + width]
    face = Image.fromarray(face).resize(size)
    return np.asarray(face)


def get_embedding(face):
    sample = np.expand_dims(face.astype("float32"), axis=0)
    embedding = _get_embedder().embeddings(sample)
    return embedding[0]