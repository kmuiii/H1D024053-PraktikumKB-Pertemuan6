# import library
import numpy as np
import perceptron as p

# inisialiasi input dan target
x = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
t = np.array([[1], [1], [1], [-1]])

# pemanggil model perceptron
model = p.Perceptron(alpha=0.1, epoch=10)
model.fit(x, t)