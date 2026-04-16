# Celebrity Look-Alike (Streamlit)

Starter Streamlit app for a celebrity look-alike project.

## What is included

- `app.py`: Streamlit UI for image upload and displaying matches
- `src/matcher.py`: placeholder deterministic matching logic
- `data/uploads/`: local storage for uploaded images
- `generate_embeddings.py`: build embedding database from `dataset/`
- `utils.py`: face extraction + FaceNet embedding helpers

## Setup steps we followed

1. Ensure Python 3.11 is selected with `pyenv` in this project:

```bash
pyenv local 3.11.11
pyenv exec python --version
```

2. (If needed) remove old environment and recreate `.venv` with Python 3.11:

```bash
rm -rf .venv
pyenv exec python -m venv .venv
source .venv/bin/activate
python --version
```

3. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

4. Add data and model files:

- Put celebrity images in `dataset/` (example: `tom_1.jpg`, `emma_2.png`).
- Place FaceNet model file at `model/facenet_keras.h5`.

5. Generate embeddings:

```bash
python generate_embeddings.py
```



6.. Run the Streamlit app:

```bash
python -m streamlit run app.py
```

## Troubleshooting from this setup

- If `python` is not found, use `python3`/`pyenv exec python`.
- If `ImportError` says functions are missing from `utils`, ensure `utils.py` is not empty and contains `extract_face()` and `get_embedding()`.
- If `ModuleNotFoundError: No module named 'tensorflow'`, install dependencies inside the activated `.venv`.
- TensorFlow/FaceNet path in this project should use Python 3.11 (not Python 3.14).

## Current status and next step

- Replace `find_lookalikes()` in `src/matcher.py` with:
  - face detection/alignment,
  - embedding model inference,
  - vector similarity search against celebrity embeddings.
- Load `embeddings.pkl` in app flow and return top cosine-similarity matches.
- Add tests for matcher behavior.
