import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

x,y=make_blobs(n_samples=100,n_features=2,centers=2,random_state=0)
y=y.reshape((y.shape[0],1))
plt.scatter(x[:,0],x[:,1],c='y')
plt.grid()
plt.show()


def initialisation(x):
    w=np.random.randn(x.shape[1],1)
    b=np.random.randn(1)
    return (w,b)
w,b=initialisation(x)

def sigmoide(x,w,b):
    z=x.dot(w)+b
    s=1/(1+np.exp(-z))
    return s
s=sigmoide(x,w,b)


def vraissemblance(s,y):
    log_loss=-1/len(y)*sum(y*np.log(s)+(1-y)*np.log(1-s))
    return log_loss

def gradient(x,s,y):
    gradient_w = 1/len(y)*np.dot(x.T,s-y)
    gradient_b = 1/len(y)*np.sum(s-y)
    return (gradient_w,gradient_b)
gradient_w,gradient_b=gradient(x,s,y)

def mise_a_jour(w,gradient_w,b,gradient_b,alpha=0.2):
    w=w-alpha*gradient_w
    b=b-alpha*gradient_b
    return (w,b)
w,b=mise_a_jour(w,gradient_w,b,gradient_b,alpha=0.2)




def perceptron(x,y,alpha,n=50):
    w,b=initialisation(x)
    log_loss_liste=[]
    for i in range(n):
        s=sigmoide(x,w,b)
        loss=vraissemblance(s,y)
        log_loss_liste.append(loss)
        gradient_w,gradient_b=gradient(x,s,y)
        w,b=mise_a_jour(w,gradient_w,b,gradient_b,alpha)
    ax = plt.gca()
    plt.grid()
    plt.plot(log_loss_liste)
    plt.savefig("plot.png", dpi=300)
    #plt.show()
    plt.close()
    for i in range(w.shape[0]):
        print(f"La valeur de w{i} est: {w[i]}!\n")
    print(f"La valeur de b est: {b}!\n")
    return w,b
w,b=perceptron(x,y,0.2,150)

def prediction(x_1,x_2,w,b):
    a=np.array([x_1,x_2])
    s=sigmoide(a,w,b)
    if s>=0.5:
        return "Classe 1"
    else:
        return "Classe 2"

print(prediction(4,4,w,b))





