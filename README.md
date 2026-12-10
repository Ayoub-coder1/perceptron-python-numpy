# Perceptron en Python (NumPy)

Implémentation à la main d'un **perceptron** (neurone artificiel) entraîné par **descente de gradient**, sans bibliothèque de machine learning. Projet personnel lié à mon TIPE sur le perceptron.

## Contenu

| Fichier | Rôle |
|---|---|
| `perceptron.py` | Perceptron entraîné sur 100 points générés avec `make_blobs` (2 classes). Enregistre la courbe de la fonction coût dans `plot.png`. |
| `perceptron_roses_tulipes.py` | Même modèle appliqué à un petit jeu de données « roses / tulipes » (10 points, 2 caractéristiques). |
| `Dataset_roses_tulipes.py` | Génère et affiche les deux classes de points (roses et tulipes) utilisées par le script précédent. |

## Principe

1. **Initialisation** aléatoire des poids `w` et du biais `b`.
2. **Modèle** : `z = X·w + b`, puis activation **sigmoïde** `s = 1 / (1 + e^-z)`.
3. **Fonction coût** : log-loss (vraisemblance).
4. **Gradients** de la log-loss par rapport à `w` et `b`, écrits sous forme vectorisée.
5. **Mise à jour** : `w = w - α·dw` et `b = b - α·db`, répétée sur plusieurs itérations.
6. **Prédiction** : classe 1 si `s ≥ 0,5`, sinon classe 2.

## Lancer le projet

```bash
pip install numpy matplotlib scikit-learn
python perceptron.py
python perceptron_roses_tulipes.py
```

`scikit-learn` sert uniquement à générer les données (`make_blobs`) ; le perceptron lui-même est codé avec NumPy.

## Technologies

Python · NumPy · Matplotlib · scikit-learn (génération des données)

## Auteur

- Ayoub INSSI
