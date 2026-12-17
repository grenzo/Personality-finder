"""Calcule les descripteurs de toutes les images et évalue le matching (Precision@10).

Requêtes : im_0.jpg de chaque célébrité (exclues du KMeans et de la base de recherche).
"""
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

from descriptors import FaceNet, ResNetImageNet, bow_histogram, cnn_features, l2n, list_images, load_rgb, sift_descriptors

KS = [50, 100, 200, 300, 400, 500]
OUT = Path("features")


def precision_at_10(D, labels, is_query):
    Q, B = D[is_query], D[~is_query]
    top10 = np.argsort(-(Q @ B.T), axis=1)[:, :10]  # argmax(D.q^T) -> 10 plus proches
    return (labels[~is_query][top10] == labels[is_query][:, None]).mean()


def main():
    OUT.mkdir(exist_ok=True)
    paths, labels = list_images()
    is_query = np.array([p.name == "im_0.jpg" for p in paths])
    np.save(OUT / "paths.npy", np.array([p.as_posix() for p in paths]))
    rgbs = [load_rgb(p) for p in tqdm(paths, desc="Chargement")]
    feats = {}

    # 1. BoW SIFT
    sifts = [sift_descriptors(im) for im in tqdm(rgbs, desc="SIFT")]
    M = np.concatenate([s for s, q in zip(sifts, is_query) if not q])  # nb_SIFT_total x 128, sans les im_0
    print(f"Matrice SIFT : {M.shape}")
    sample = M[np.random.default_rng(0).choice(len(M), min(len(M), 200_000), replace=False)]  # échantillon pour le KMeans
    for K in KS:
        km = MiniBatchKMeans(n_clusters=K, batch_size=10000, n_init=1, max_iter=50, random_state=0).fit(sample)
        print(f"KMeans K={K} terminé", flush=True)
        np.save(OUT / f"centers_{K}.npy", km.cluster_centers_)
        feats[f"bow_sift_K{K}"] = np.stack([bow_histogram(s, km.cluster_centers_) for s in sifts])

    # 2. CNN ImageNet et CNN visages
    for ext in (ResNetImageNet(), FaceNet()):
        feats[ext.name] = cnn_features(ext, rgbs)
        print(f"{ext.name} terminé", flush=True)

    # 3-4. Matching et évaluation
    lines = ["| Descripteur | Dim | P@10 (produit scalaire brut) | P@10 (vecteurs normalisés L2) |", "|---|---|---|---|"]
    for name, D in feats.items():
        np.save(OUT / f"{name}.npy", D)
        raw, norm = precision_at_10(D, labels, is_query), precision_at_10(l2n(D), labels, is_query)
        lines.append(f"| {name} | {D.shape[1]} | {raw:.3f} | {norm:.3f} |")
        print(lines[-1])
    Path("results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
