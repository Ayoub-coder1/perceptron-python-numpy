import numpy as np
import matplotlib.pyplot as plt
n=5
# Générer des points pour la première classe (classe 1)
np.random.seed(0)  # Pour des résultats reproductibles
x1 = np.random.rand(n) * 10 + 5  # Valeurs entre 5 et 15
y1 = np.random.rand(n) * 10 + 5  # Valeurs entre 5 et 15

# Générer des points pour la deuxième classe (classe 2)
x2 = np.random.rand(n) * 10 + 15  # Valeurs entre 15 et 25
y2 = np.random.rand(n) * 10 + 15  # Valeurs entre 15 et 25

# Tracer les points des deux classes
plt.scatter(x1, y1, color='red', label='Classe 1: Rose')
plt.scatter(x2, y2, color='blue', label='Classe 2: Tulipe')

# Ajouter une ligne de séparation
plt.plot([0, 30], [28, 0], 'k--')  # Ligne en pointillés

# Ajouter un titre et des étiquettes aux axes
plt.title('Deux classes de points linéairement séparables: Roses vs Tulipes')
plt.xlabel('X1')
plt.ylabel('X2')

# Ajouter une légende
plt.legend()

# Afficher le graphique
plt.axis([0, 30, 0, 30])  # Limites des axes x et y pour bien visualiser les points
plt.grid(True)
plt.show()
print(x1,x2)
print("pause")
print(y1,y2)
