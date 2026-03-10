import cv2
import numpy as np
import os

class FaceRecognitionPCA:
    def __init__(self, n_components=30):
        self.n_components = n_components
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.mean = None
        self.eigenvectors = None
        self.projections = None
        self.labels = []

    def detect_face(self, image):
        if len(image.shape) == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face = gray[y:y+h, x:x+w]
        else:
            face = gray
        return cv2.resize(face, (100, 100))

    def load_dataset(self, dataset_path):
        X, y = [], []
        for person_name in sorted(os.listdir(dataset_path)):
            person_folder = os.path.join(dataset_path, person_name)
            if not os.path.isdir(person_folder):
                continue
            for img_file in sorted(os.listdir(person_folder)):
                img_path = os.path.join(person_folder, img_file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                face = self.detect_face(img)
                X.append(face.flatten())
                y.append(person_name)
        print(f"Dataset charge : {len(X)} images, {len(set(y))} personnes")
        return np.array(X, dtype=np.float64), y

    def compute_pca(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        L = X_centered @ X_centered.T
        eigenvalues, eigenvectors_small = np.linalg.eigh(L)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors_small = eigenvectors_small[:, idx]
        eigenvectors = X_centered.T @ eigenvectors_small
        for i in range(eigenvectors.shape[1]):
            norm = np.linalg.norm(eigenvectors[:, i])
            if norm > 0:
                eigenvectors[:, i] /= norm
        self.eigenvectors = eigenvectors[:, :self.n_components]
        print(f"PCA calculee avec {self.n_components} composantes")

    def project(self, face_vector):
        return self.eigenvectors.T @ (face_vector - self.mean)

    def fit(self, dataset_path):
        X, self.labels = self.load_dataset(dataset_path)
        self.compute_pca(X)
        self.projections = np.array([self.project(x) for x in X])

    def recognize(self, image_path, threshold=5000):
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None, None, "Image introuvable"
        face = self.detect_face(img)
        proj = self.project(face.flatten().astype(np.float64))
        distances = np.linalg.norm(self.projections - proj, axis=1)
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]
        identity = self.labels[min_idx]
        decision = "Match" if min_dist < threshold else "No Match"
        return identity, min_dist, decision