"""Application web : à quelle célébrité ressembles-tu ? (lancer evaluate.py avant)"""
import sys

import gradio as gr
import numpy as np

from descriptors import FaceNet, ResNetImageNet, bow_histogram, crop_face, l2n, load_rgb, sift_descriptors

PATHS = np.load("features/paths.npy")
CHOICES = ["facenet_vggface2", "resnet50_imagenet"] + [f"bow_sift_K{K}" for K in (50, 100, 200, 300, 400, 500)]
D = {name: l2n(np.load(f"features/{name}.npy")) for name in CHOICES}  # matrices N x K
CNN = {e.name: e for e in (FaceNet(), ResNetImageNet())}


def describe(face, name):
    if name.startswith("bow_sift"):
        return bow_histogram(sift_descriptors(face), np.load(f"features/centers_{name.split('K')[-1]}.npy"))
    return CNN[name]([face])[0]


def match(image, name):
    if image is None:
        return None, None, "Prends ou charge une photo."
    face, found = crop_face(image)
    q = l2n(describe(face, name))
    i = int(np.argmax(D[name] @ q))  # argmax(D.q^T)
    msg = f"Célébrité n°{PATHS[i].split('/')[-2]} (score {D[name][i] @ q:.3f})"
    return face, load_rgb(PATHS[i]), msg + ("" if found else " (aucun visage détecté : image entière utilisée)")


demo = gr.Interface(
    fn=match,
    inputs=[gr.Image(sources=["webcam", "upload"], type="numpy", label="Ta photo"),
            gr.Dropdown(CHOICES, value=CHOICES[0], label="Descripteur")],
    outputs=[gr.Image(label="Visage détecté (150x150)"), gr.Image(label="Célébrité la plus proche"), gr.Textbox(label="Résultat")],
    title="À quelle personnalité tu ressembles ?",
)

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
