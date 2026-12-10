import numpy as np
import matplotlib.pyplot as plt

# Utiliser les matrices fournies
x1_x2 = np.array([
    [10.48813504, 11.45894113],
    [12.15189366, 9.37587211],
    [11.02763376, 13.91773001],
    [10.44883183, 14.63662761],
    [9.23654799, 8.83441519],
    [22.91725038, 15.871293],
    [20.2889492, 15.20218397],
    [20.68044561, 23.32619846],
    [24.25596638, 22.78156751],
    [15.71036058, 23.70012148]
])

y2 = np.array([
    [0],
    [0],
    [0],
    [0],
    [0],
    [1],
    [1],
    [1],
    [1],
    [1]
])

# Afficher le graphique des points
plt.scatter(x1_x2[:,0], x1_x2[:,1], c='y')
plt.grid()
plt.show()

def initialisation(x):
    w = np.random.randn(x.shape[1], 1)
    b = np.random.randn(1)
    return w, b

w, b = initialisation(x1_x2)

def sigmoide(x, w, b):
    z = x.dot(w) + b
    s = 1 / (1 + np.exp(-z))
    return s

s = sigmoide(x1_x2, w, b)

def vraissemblance(s, y):
    log_loss = -np.mean(y * np.log(s) + (1 - y) * np.log(1 - s))
    return log_loss

def gradient(x, s, y):
    gradient_w = np.mean(x.T.dot(s - y), axis=1, keepdims=True)
    gradient_b = np.mean(s - y)
    return gradient_w, gradient_b

gradient_w, gradient_b = gradient(x1_x2, s, y2)

def mise_a_jour(w, gradient_w, b, gradient_b, alpha=0.2):
    w = w - alpha * gradient_w
    b = b - alpha * gradient_b
    return w, b

w, b = mise_a_jour(w, gradient_w, b, gradient_b, alpha=0.2)

def perceptron(x, y, alpha, n=50):
    w, b = initialisation(x)
    for i in range(n):
        s = sigmoide(x, w, b)
        gradient_w, gradient_b = gradient(x, s, y)
        w, b = mise_a_jour(w, gradient_w, b, gradient_b, alpha)
    for i in range(w.shape[0]):
        print(f"La valeur de w{i} est: {w[i]}!\n")
    print(f"La valeur de b est: {b}!\n")
    return w, b

w, b = perceptron(x1_x2, y2, 0.2, 150)

def prediction(x_1, x_2, w, b):
    a = np.array([x_1, x_2])
    s = sigmoide(a, w, b)
    if s >= 0.5:
        return "Classe 1: Y=1"
    else:
        return "Classe 2: Y=0"

print(prediction(22,24, w, b))
