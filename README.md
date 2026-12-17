# À quelle personnalité tu ressembles ?

Projet de vision par ordinateur. Tu te prends en photo (ou tu en charges une), l'application trouve ton visage et te montre la célébrité qui te ressemble le plus, parmi 1 000 célébrités (10 929 photos tirées de MillionCelebs).

Le rapport complet est dans [`rapport/rapport.pdf`](rapport/rapport.pdf) (version Word : [`rapport/rapport.docx`](rapport/rapport.docx)).

## L'idée en bref

Pour comparer deux visages, on transforme chaque photo en une liste de nombres (un **descripteur**). Deux photos qui se ressemblent doivent donner des listes proches. On a testé trois façons de faire :

1. **Sac de mots visuels (SIFT)** : on repère des petits détails dans l'image (coins, contours), on les range en K familles avec les KMeans (K = 50 à 500), puis on compte combien de détails tombent dans chaque famille. L'image devient un histogramme de K cases.
2. **ResNet-50 entraîné sur ImageNet** ([`microsoft/resnet-50`](https://huggingface.co/microsoft/resnet-50)) : un réseau de neurones qui a appris à reconnaître des objets. On garde sa couche « Global Average Pooling » (2 048 nombres).
3. **FaceNet entraîné sur des visages** ([`py-feat/facenet`](https://huggingface.co/py-feat/facenet)) : un réseau de neurones qui a appris à distinguer des personnes (base VGGFace2). On garde son vecteur de sortie (512 nombres).

Pour une nouvelle photo, OpenCV trouve le visage (cascade de Haar), on le recadre en 150x150 pixels, on calcule son descripteur `q` et on prend l'image de la base qui donne le plus grand produit scalaire : `argmax(D.qᵀ)`.

## Résultats

On prend la photo `im_0.jpg` de chaque célébrité comme requête et on cherche dans les autres photos. La **Precision@10** dit combien des 10 photos trouvées sont la bonne personne (1 = parfait, le hasard donne 0,001).

| Descripteur | Taille | P@10 (produit scalaire brut) | P@10 (vecteurs normalisés) |
|---|---|---|---|
| BoW SIFT, K=50 | 50 | 0,009 | 0,024 |
| BoW SIFT, K=100 | 100 | 0,013 | 0,027 |
| BoW SIFT, K=200 | 200 | 0,019 | 0,029 |
| BoW SIFT, K=300 | 300 | 0,021 | 0,031 |
| BoW SIFT, K=400 | 400 | 0,024 | **0,033** |
| BoW SIFT, K=500 | 500 | 0,024 | 0,032 |
| ResNet-50 (ImageNet) | 2048 | 0,058 | **0,100** |
| FaceNet (visages) | 512 | **0,829** | **0,829** |

« Normalisés » veut dire qu'on met tous les vecteurs à la même longueur avant le produit scalaire : on compare alors seulement leur direction.

![Exemples](rapport/exemples.jpg)

*Chaque ligne : la photo requête à gauche, puis les 5 photos les plus proches (vert = bonne personne, rouge = erreur). Deux lignes par méthode : BoW SIFT (K=500), puis ResNet-50, puis FaceNet.*

**Ce qu'on retient :**
- **SIFT** fait à peine mieux que le hasard. Il voit des petits motifs (cheveux, fond, vêtements) mais pas « qui » est la personne.
- **ResNet-50** fait mieux (1 bonne photo sur 10) : il trouve des photos qui *ont l'air* proches (même pose, même couleur de cheveux, même éclairage), mais il n'a jamais appris à reconnaître une personne.
- **FaceNet** est de loin le meilleur (8 bonnes photos sur 10), parce qu'il a été entraîné exactement pour ça : reconnaître une personne quels que soient l'angle, la lumière ou l'expression. C'est lui que l'application utilise par défaut.
- Un K plus grand aide un peu SIFT jusqu'à environ 400, ensuite ça ne bouge plus.
- Normaliser les vecteurs aide SIFT et ResNet. Pour FaceNet ça ne change rien, ses vecteurs ont déjà tous la même longueur.

## Lancer le projet

**Sur Google Colab (conseillé, avec GPU)** : ouvrir [`colab.ipynb`](https://colab.research.google.com/github/grenzo/Personality-finder/blob/main/colab.ipynb), choisir un GPU (Exécution > Modifier le type d'exécution), puis Exécution > Tout exécuter. Cliquer ensuite sur le lien « Ouvrir l'application » sous la dernière cellule : l'appli s'ouvre dans un nouvel onglet, ce qui est nécessaire pour que le navigateur autorise la webcam.

**Sur son PC** :

```bash
pip install -r requirements.txt
pip install --no-deps facenet-pytorch
mkdir -p data && curl -L https://pageperso.lis-lab.fr/stephane.ayache/faces.tgz | tar -xz -C data
python evaluate.py   # calcule les descripteurs et la Precision@10 (results.md)
python figure.py     # figure d'exemples (rapport/exemples.jpg)
python app.py        # application web sur http://127.0.0.1:7860
```

## Fichiers

- `descriptors.py` : lecture des images, détection du visage, BoW SIFT, ResNet-50, FaceNet
- `evaluate.py` : calcul des descripteurs, KMeans, Precision@10
- `figure.py` : figure d'exemples
- `app.py` : application web (Gradio)
- `colab.ipynb` : tout lancer sur Google Colab
- `rapport/` : rapport (Word et PDF) et figure d'exemples
