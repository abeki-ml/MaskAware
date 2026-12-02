
import streamlit as st
import cv2
import numpy as np

from face_engine import FaceEngine
from database import create_table, register_user, get_users


# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="MaskAware",
    page_icon="🔐",
    layout="centered"
)

st.title("🔐 MaskAware")
st.subheader("AI-Powered Face Verification")
st.caption("Verify identities with or without a face mask.")


# -----------------------------
# LOAD DATABASE AND AI MODEL
# -----------------------------

create_table()


@st.cache_resource
def load_engine():
    return FaceEngine()


engine = load_engine()


# -----------------------------
# IMAGE PROCESSING
# -----------------------------

def process_image(uploaded_file):

    image_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to read image.")

    return image


# -----------------------------
# TABS
# -----------------------------

register_tab, verify_tab = st.tabs([
    "📝 Register",
    "🔍 Verify"
])


# ==========================================
# REGISTRATION
# ==========================================

with register_tab:

    st.header("Register your face")

    name = st.text_input(
        "Enter your full name"
    )

    st.write(
        "Take a clear picture of your face. "
        "You do not need to wear a mask."
    )

    registration_photo = st.camera_input(
        "Capture registration photo",
        key="registration_camera"
    )

    if st.button(
        "Register Face",
        use_container_width=True
    ):

        if not name.strip():

            st.error("Please enter your name.")

        elif registration_photo is None:

            st.error("Please capture your face.")

        else:

            try:

                image = process_image(
                    registration_photo
                )

                # Generate original and synthetic-mask embeddings
                embeddings = engine.get_registration_embeddings(
                    image
                )

                # Store both embeddings
                for embedding in embeddings:

                    register_user(
                        name.strip(),
                        embedding
                    )

                st.success(
                    f"{name} registered successfully!"
                )

                

            except Exception as e:

                st.error(
                    f"Registration failed: {str(e)}"
                )


# ==========================================
# FACE VERIFICATION
# ==========================================

with verify_tab:

    st.header("Verify your identity")

    st.write(
        "Capture your face. You can wear a face mask."
    )

    verification_photo = st.camera_input(
        "Capture verification photo",
        key="verification_camera"
    )

    threshold = 0.45

    if st.button(
        "Verify Identity",
        use_container_width=True
    ):

        if verification_photo is None:

            st.error("Please capture a verification photo.")

        else:

            try:

                image = process_image(
                    verification_photo
                )

                # Extract embedding from the new face
                new_embedding = engine.get_embedding(
                    image
                )

                users = get_users()

                if not users:

                    st.warning(
                        "No registered users found."
                    )

                else:

                    best_matches = {}

                    # Compare against every stored template
                    for user in users:

                        score = engine.compare_faces(
                            new_embedding,
                            user["embedding"]
                        )

                        username = user["name"]

                        if (
                            username not in best_matches
                            or score > best_matches[username]
                        ):

                            best_matches[username] = score

                    # Find the strongest matching identity
                    best_name = max(
                        best_matches,
                        key=best_matches.get
                    )

                    best_score = best_matches[best_name]

                    st.divider()

                    st.metric(
                        "Similarity Score",
                        f"{best_score:.4f}"
                    )

                    if best_score >= threshold:

                        st.success(
                            f"Identity verified: {best_name}"
                        )

                    else:

                        st.error(
                            "Identity not verified."
                        )

            except Exception as e:

                st.error(
                    f"Verification failed: {str(e)}"
                )


# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "MaskAware | Face Verification MVP"
)
