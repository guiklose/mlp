from mlp import MLP
import numpy as np
import matplotlib.pyplot as plt
import kagglehub
import os
import pandas as pd
from sklearn.model_selection import train_test_split


# Dados simples
X = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
y = np.array([[0, 1, 1, 1]])

# Configuração da rede
layer_architecture = [
    {"layer": 1, "neuron_count": 8, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 2, "neuron_count": 1, "activation_func": MLP.sigmoid, "cost_func": "mse"}
]

# Criar rede
mlp = MLP(layer_architecture, input_size=2, learning_rate=0.1, cost_function='mse')

# Treinar
history = mlp.train(X, y, epochs=1000)

# Predizer
y_pred = mlp.feedforward(X)

plt.plot(history['epochs'], history['loss'])
plt.title('Evolução da Função de Custo (Loss)')
plt.xlabel('Épocas')
plt.ylabel('Loss')
plt.grid(True)
plt.show()
