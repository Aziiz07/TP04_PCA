import cv2
import numpy as np
import matplotlib.pyplot as plt
from face_recognition_pca import FaceRecognitionPCA

DATASET_PATH = "dataset"
TEST_IMAGE = "test_images/test_autre.pgm"
THRESHOLD    = 5000

# ── Entrainement ──────────────────────────────────────────
model = FaceRecognitionPCA(n_components=30)
model.fit(DATASET_PATH)

# ── Reconnaissance ────────────────────────────────────────
identity, distance, decision = model.recognize(TEST_IMAGE, threshold=THRESHOLD)
print(f"\nResultats :")
print(f"   Identite predite  : {identity}")
print(f"   Distance minimale : {distance:.2f}")
print(f"   Decision          : {decision}")

# ── Affichage ─────────────────────────────────────────────
img = cv2.imread(TEST_IMAGE, cv2.IMREAD_GRAYSCALE)
plt.figure(figsize=(4, 4))
plt.imshow(img, cmap='gray')
plt.title(f"{identity} — {distance:.0f}\n{decision}", fontsize=12)
plt.axis('off')
plt.tight_layout()
plt.savefig("resultat.png")  # Sauvegarde au lieu d'afficher
plt.close()

# ── Experimentation : effet de k ──────────────────────────
print("\nEffet du nombre de composantes k :")
print(f"{'k':>5} | {'Distance':>10} | Decision")
print("-" * 35)
for k in [10, 20, 50]:
    m = FaceRecognitionPCA(n_components=k)
    m.fit(DATASET_PATH)
    _, dist, dec = m.recognize(TEST_IMAGE, threshold=THRESHOLD)
    print(f"{k:>5} | {dist:>10.2f} | {dec}")