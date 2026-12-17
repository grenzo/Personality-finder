# À quelle personnalité tu ressembles ?

Projet de vision par ordinateur : une application web qui prend une photo (webcam ou fichier), détecte le visage et renvoie la célébrité la plus ressemblante parmi un échantillon de MillionCelebs (1 000 célébrités, 11 photos chacune).

## Méthode

1. **BoW SIFT** : extraction des SIFT de toutes les images (matrice `nb_SIFT_total x 128`, sans les `im_0`), KMeans pour K ∈ {50, 100, 200, 300, 400, 500}, puis histogramme des fréquences des mots visuels (dimension K).
2. **CNN ImageNet** : [`microsoft/resnet-50`](https://huggingface.co/microsoft/resnet-50), sortie de la couche Global Average Pooling (2048).
3. **CNN visages** : FaceNet InceptionResnetV1 entraîné sur VGGFace2 ([`py-feat/facenet`](https://huggingface.co/py-feat/facenet)), embedding après le GAP (512).
4. **Matching** : matrice `D` (N x K), visage de la requête détecté par cascade de Haar OpenCV puis redimensionné en 150x150, descripteur `q`, image la plus proche = `argmax(D.qᵀ)`.
5. **Évaluation** : une requête par célébrité (`im_0.jpg`), recherche parmi les autres images (`im_1` à `im_10`), métrique Precision@10.

## Résultats (Precision@10, 1 000 requêtes)

Voir `results.md` (généré par `evaluate.py`).


## Utilisation

```bash
pip install -r requirements.txt
pip install --no-deps facenet-pytorch
mkdir -p data && curl -L https://pageperso.lis-lab.fr/stephane.ayache/faces.tgz | tar -xz -C data
python evaluate.py      # descripteurs + Precision@10 -> features/, results.md
python app.py           # application web (Gradio), --share pour un lien public
```

Sur Google Colab (GPU) : ouvrir `colab.ipynb` et exécuter toutes les cellules.

## Fichiers

- `descriptors.py` : chargement des images, détection du visage, BoW SIFT, ResNet-50, FaceNet
- `evaluate.py` : calcul des descripteurs, KMeans, Precision@10
- `app.py` : application web
- `colab.ipynb` : exécution sur Google Colab
