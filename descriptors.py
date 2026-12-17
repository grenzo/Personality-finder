"""Descripteurs d'images : BoW SIFT, CNN ImageNet (ResNet-50), CNN visages (FaceNet)."""
from pathlib import Path

import cv2
import numpy as np
import torch

SIZE = 150
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Données ----------
def list_images(root="data"):
    paths = sorted(Path(root).glob("*/im_*.jpg"))
    labels = np.array([p.parent.name for p in paths])
    return paths, labels


def load_rgb(path):
    """Image RGB redimensionnée en 150x150."""
    img = cv2.imread(str(path))
    return cv2.cvtColor(cv2.resize(img, (SIZE, SIZE)), cv2.COLOR_BGR2RGB)


# ---------- Détection du visage (requête) ----------
_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def crop_face(rgb, margin=0.2):
    """Détecte le plus grand visage (Haar cascade OpenCV) et le renvoie en 150x150."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = _cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return cv2.resize(rgb, (SIZE, SIZE)), False
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(margin * w)
    H, W = rgb.shape[:2]
    face = rgb[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]
    return cv2.resize(face, (SIZE, SIZE)), True


# ---------- 1. Bag of Visual Words (SIFT) ----------
_sift = cv2.SIFT_create()


def sift_descriptors(rgb):
    _, d = _sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    return d if d is not None else np.zeros((0, 128), np.float32)


def bow_histogram(sift, centers):
    """Histogramme des fréquences des mots visuels (dimension K)."""
    K = len(centers)
    if len(sift) == 0:
        return np.zeros(K, np.float32)
    dist = (centers ** 2).sum(1)[None] - 2 * sift @ centers.T  # distance euclidienne au carré (à une constante près)
    words = dist.argmin(1)
    return (np.bincount(words, minlength=K) / len(words)).astype(np.float32)


# ---------- 2. CNN pré-entraînés (Hugging Face) ----------
class ResNetImageNet:
    """ResNet-50 entraîné sur ImageNet : sortie de la couche Global Average Pooling (2048)."""
    name = "resnet50_imagenet"

    def __init__(self):
        from transformers import AutoImageProcessor, ResNetModel
        self.proc = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
        self.model = ResNetModel.from_pretrained("microsoft/resnet-50").to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, rgbs):
        x = self.proc(images=list(rgbs), return_tensors="pt")["pixel_values"].to(DEVICE)
        return self.model(pixel_values=x).pooler_output.flatten(1).cpu().numpy()


class FaceNet:
    """InceptionResnetV1 entraîné sur des visages (VGGFace2) : embedding après le GAP (512)."""
    name = "facenet_vggface2"

    def __init__(self):
        from facenet_pytorch.models.inception_resnet_v1 import InceptionResnetV1
        from huggingface_hub import hf_hub_download
        self.model = InceptionResnetV1(classify=False)
        # Poids FaceNet (VGGFace2) au format PyTorch historique : révision figée, fichier vérifié
        w = hf_hub_download("py-feat/facenet", "facenet_20180402_114759_vggface2.pth",
                            revision="aa26fd7b1302dd03b667a90f3898e037c42635c1")
        sd = torch.load(w, map_location="cpu", weights_only=False)
        self.model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("logits")})
        self.model.to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, rgbs):
        x = np.stack([cv2.resize(im, (160, 160)) for im in rgbs]).astype(np.float32)
        x = torch.from_numpy((x - 127.5) / 128.0).permute(0, 3, 1, 2).to(DEVICE)
        return self.model(x).cpu().numpy()


def cnn_features(extractor, rgbs, batch=64):
    return np.concatenate([extractor(rgbs[i:i + batch]) for i in range(0, len(rgbs), batch)])


# ---------- 3. Comparaison ----------
def l2n(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)
