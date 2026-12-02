# 🔐 MaskAware
### AI-Powered Face Verification

**🌐 Live demo:** [maskaware1234.streamlit.app](https://maskaware1234.streamlit.app/)

MaskAware is a face verification application built with Python and Artificial Intelligence. It allows users to register their facial information and verify their identity using a camera.

The project explores face verification in situations where users may or may not be wearing a face mask.

## 🚀 Features

- **Face Registration:** Register users using their facial images.
- **Face Detection:** Detect faces from camera input.
- **Face Embeddings:** Extract numerical representations of facial features.
- **Face Verification:** Compare facial embeddings to check whether two face samples may belong to the same person.
- **Synthetic Mask Augmentation:** Experiment with generating artificial face masks during registration.
- **Similarity Scoring:** Calculate similarity between facial embeddings.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| InsightFace | Face detection and recognition |
| Buffalo_L | Pretrained face analysis model pack |
| ONNX Runtime | Executes the machine-learning models |
| OpenCV | Image processing |
| NumPy | Numerical operations and embedding comparison |
| Pillow | Image handling |
| SQLite | Local database for registered users |

## ⚙️ How It Works

1. A user captures a facial image through the camera.
2. InsightFace detects the face.
3. The system extracts a face embedding.
4. During registration, the system also attempts to generate a synthetic masked-face sample.
5. The embeddings are stored in an SQLite database.
6. During verification, a new facial embedding is extracted.
7. The system compares it with stored embeddings using cosine similarity.
8. The system displays whether the identity passes the configured similarity threshold.

## 📁 Project Structure

```text
MaskAware/
│
├── app.py
├── face_engine.py
├── database.py
├── requirements.txt
├── packages.txt
├── README.md
│
├── data/
│   └── maskaware.db   (created automatically; not committed)
│
└── models/
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/abeki-ml/MaskAware.git
cd MaskAware
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🗄️ Database

MaskAware uses SQLite to store registered users and their facial embeddings.

The database stores:
- User ID
- User name
- Face embedding

The database file is created automatically when the application runs.

## ⚠️ Limitations

- Synthetic mask augmentation is experimental and does not guarantee reliable masked-face recognition.
- The pretrained model has not been specifically fine-tuned for this project to guarantee mask robustness.
- The similarity threshold is an initial testing value and requires evaluation using representative data.
- Verification performance may vary depending on lighting, camera quality, face position, and occlusion.

## 🔒 Privacy and Responsible Use

MaskAware handles biometric information. Use it only with informed user consent. Facial embeddings should be protected, and users should be able to request deletion of their registered data.

This project is an experimental MVP and should not be used as the sole basis for high-stakes identity decisions.

## 👩‍💻 Project Status

Deployed on Streamlit Community Cloud ([live demo](https://maskaware1234.streamlit.app/)) and still under active development.

---

**MaskAware — Exploring AI-powered face verification with facial occlusion.**
