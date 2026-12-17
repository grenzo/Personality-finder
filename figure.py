"""Figure d'exemples du rapport : requête + 5 plus proches voisins (vert = bonne personne, rouge = erreur)."""
import cv2
import numpy as np

from descriptors import l2n, load_rgb

paths = np.load("features/paths.npy")
labels = np.array([p.split("/")[-2] for p in paths])
is_q = np.array([p.endswith("im_0.jpg") for p in paths])
qi, bi = np.where(is_q)[0], np.where(~is_q)[0]

rows = []
for name in ("bow_sift_K500", "resnet50_imagenet", "facenet_vggface2"):
    D = l2n(np.load(f"features/{name}.npy"))
    for q in qi[[3, 42]]:
        top = bi[np.argsort(-(D[bi] @ D[q]))[:5]]
        tiles = [cv2.copyMakeBorder(load_rgb(paths[q]), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))]
        tiles.append(np.full((158, 20, 3), 255, np.uint8))
        for t in top:
            color = (0, 180, 0) if labels[t] == labels[q] else (220, 0, 0)
            tiles.append(cv2.copyMakeBorder(load_rgb(paths[t]), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=color))
        rows.append(np.hstack(tiles))
cv2.imwrite("rapport/exemples.jpg", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
