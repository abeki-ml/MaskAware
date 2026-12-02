
import streamlit as st
import cv2
import numpy as np

from face_engine import FaceEngine
from database import create_table, register_user, get_users

st.set_page_config(
    page_title="MaskAware",
    page_icon="🔐",
    layout="centered"
)

st.title("🔐 MaskAware")
st.caption("Mask-friendly AI Face Verification")

create_table()


@st.cache_resource
def load_engine():
    return FaceEngine()


engine = load_engine()

tab1, tab2 = st.tabs(["Register", "Verify"])


def process_image(uploaded_file):
    image_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Invalid image")

    return image


with tab1:

    st.subheader("Register your face")

    name = st.text_input("Your name")

    registration_image = st.camera_input(
        "Take your registration photo"
    )

    if registration_image and st.button("Register Face"):

        try:
            image = process_image(registration_image)
            embedding = engine.get_embedding(image)

            if not name.strip():
                st.error("Please enter your name")
            else:
                register_user(name.strip(), embedding)
                st.success("Registration successful!")

        except Exception as e:
            st.error(str(e))


with tab2:

    st.subheader("Verify your identity")

    verification_image = st.camera_input(
        "Take a verification photo (mask allowed)"
    )

    threshold = st.slider(
        "Verification threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.45,
        step=0.01
    )

    if verification_image and st.button("Verify Identity"):

        try:
            image = process_image(verification_image)
            new_embedding = engine.get_embedding(image)

            users = get_users()

            if not users:
                st.warning("No registered users found.")

            else:
                scores = []

                for user in users:
                    score = engine.compare_faces(
                        new_embedding,
                        user["embedding"]
                    )

                    scores.append((score, user["name"]))

                best_score, best_name = max(scores)

                st.metric(
                    "Similarity score",
                    f"{best_score:.4f}"
                )

                if best_score >= threshold:
                    st.success(f"Identity verified: {best_name}")
                else:
                    st.error("Identity not verified.")

        except Exception as e:
            st.error(str(e))
