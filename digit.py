from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import numpy as np

digits = load_digits()

sd = StandardScaler()
DATA = sd.fit_transform(digits.data)

cov = np.cov(DATA.T)
eigenValues, eigenVectors = np.linalg.eig(cov)

dim = 3
eigenValueIdx = np.argsort(eigenValues)[-dim:]
eigenVector = eigenVectors[:,eigenValueIdx]

result = DATA @ eigenVector

fig = plt.figure(figsize=(10,5))
ax1 = fig.add_subplot(1, 2, 1)
sc1 = ax1.scatter(result[:,0], result[:,1],
                  c=digits.target, cmap='tab10')
ax1.set_title("2D PCA")
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
sc2 = ax2.scatter(result[:,0], result[:,1], result[:,2],
                  c=digits.target, cmap='tab10')
ax2.set_title("3D PCA")
plt.colorbar(sc2, ax=ax2)

plt.show()