
import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceEngine:

    def __init__(self):
        self.model = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )

        self.model.prepare(
            ctx_id=-1,
            det_size=(640, 640)
        )

    def detect_face(self, image):
        faces = self.model.get(image)

        if len(faces) == 0:
            raise ValueError("No face detected")

        if len(faces) > 1:
            raise ValueError("Multiple faces detected")

        return faces[0]

    def get_embedding(self, image):
        face = self.detect_face(image)
        return face.normed_embedding

    def create_synthetic_mask(self, image, face):
        """
        Generate an artificial mask over the lower face.
        Uses facial landmarks to estimate mask placement.
        """

        masked_image = image.copy()

        x1, y1, x2, y2 = face.bbox.astype(int)

        nose_x, nose_y = face.kps[2]

        width = x2 - x1
        height = y2 - y1

        left = x1 + int(width * 0.12)
        right = x2 - int(width * 0.12)

        top = int(nose_y - height * 0.12)
        bottom = y2 - int(height * 0.04)

        polygon = np.array([
            [left, top],
            [int(nose_x), top - int(height * 0.06)],
            [right, top],
            [right, bottom],
            [left, bottom]
        ], dtype=np.int32)

        cv2.fillConvexPoly(
            masked_image,
            polygon,
            (180, 190, 200)
        )

        # Draw the upper seam of the mask
        cv2.polylines(
            masked_image,
            [polygon[:3]],
            False,
            (100, 110, 120),
            2
        )

        return masked_image

    def get_registration_embeddings(self, image):

        face = self.detect_face(image)

        original_embedding = face.normed_embedding

        masked_image = self.create_synthetic_mask(
            image,
            face
        )

        masked_faces = self.model.get(masked_image)

        if not masked_faces:
            return [original_embedding]

        masked_embedding = masked_faces[0].normed_embedding

        return [
            original_embedding,
            masked_embedding
        ]

    def compare_faces(self, embedding1, embedding2):

        return float(
            np.dot(embedding1, embedding2)
        )
