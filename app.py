import streamlit as st
import pickle
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
import cv2
from utils import extract_face, get_embedding

st.set_page_config(page_title="Celebrity Look-Alike", layout="wide")

st.title("🎭 Celebrity Look-Alike Finder")

# Load embeddings
with open("embeddings.pkl", "rb") as f:
    embeddings, names, image_paths = pickle.load(f)

uploaded_file = st.file_uploader("Upload your photo", type=["jpg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.image(image, caption="Your Photo", width="stretch")

    # Save temp
    image.save("temp.jpg")

    try:
        # Extract embedding
        face = extract_face("temp.jpg")
        user_embedding = get_embedding(face)

        # Compute similarity
        similarities = cosine_similarity(
            [user_embedding], embeddings
        )[0]

        # 🔥 Get BEST match only
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        match_percent = float(best_score) * 100

        with col2:
            st.subheader("Best Match 👇")

            celeb_img = Image.open(image_paths[best_idx])
            celeb_name = names[best_idx].replace("_", " ").title()

            st.image(celeb_img, width="stretch")
            st.markdown(f"## 🎭 {celeb_name}")

            st.progress(float(best_score))
            st.markdown(f"### 🔥 Match Score: {match_percent:.1f}%")

            # 🎯 Interpretation
            if match_percent > 80:
                st.success("Very high similarity — strong facial match")
            elif match_percent > 60:
                st.info("Moderate similarity — some features match")
            else:
                st.warning("Low similarity — limited resemblance")

        # ---------------------------
        # 🔍 Face Blend Comparison
        # ---------------------------
        st.subheader("🔍 Face Comparison")

        user_img = cv2.imread("temp.jpg")
        celeb_img_cv = cv2.imread(image_paths[best_idx])

        user_img = cv2.resize(user_img, (160, 160))
        celeb_img_cv = cv2.resize(celeb_img_cv, (160, 160))

        blended = cv2.addWeighted(user_img, 0.5, celeb_img_cv, 0.5, 0)

        st.image(blended, caption="Blended Face (Visual Similarity)", width=300)

    except Exception as e:
        st.error("⚠️ Face not detected properly. Try another image.")
        st.write(e)