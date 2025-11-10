import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
from mlp import MLP
import matplotlib.pyplot as plt


# Baixar dataset
path = kagglehub.dataset_download("mathchi/diabetes-data-set")

# Ler arquivo CSV
data = pd.read_csv(path + "/diabetes.csv")

print(data.head())

# Separar entrada (X) e saída (y)
X = data.drop(columns=["Outcome"]).values  # 8 features
y = data["Outcome"].values.reshape(-1, 1)  # Saída binária (0 ou 1)

# Normalizar (média 0, desvio 1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dividir entre treino e teste (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print("Formato X_train:", X_train.shape)
print("Formato y_train:", y_train.shape)
print("Formato X_test:", X_test.shape)
print("Formato y_test:", y_test.shape)

# Configurar MLP
'''
Aqui definimos o tamanho das camadas e as funções de ativação.
Como é classificação binária, usamos:
ReLU nas camadas ocultas
Sigmoid na camada de saída
Binary Crossentropy como função de custo
'''
layer_architecture = [
    {"layer": 1, "neuron_count": 8, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 2, "neuron_count": 4, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 3, "neuron_count": 1, "activation_func": MLP.sigmoid, "cost_func": "binary_crossentropy"}
]


mlp = MLP(layer_architecture, input_size=X_train.shape[1], learning_rate=0.05, cost_function="binary_crossentropy")

# Treinar a rede
history = mlp.train(X_train.T, y_train.T, epochs=1000, verbose=True)
y_pred, _ = mlp.feedforward(X_test.T)

# Visualizar o aprendizado
plt.plot(history["epochs"], history["loss"])
plt.title("Evolução da Função de Custo")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.show()

# Avaliar o modelo
# Predição
y_pred, _ = mlp.feedforward(X_test.T)
y_pred_binary = (y_pred > 0.5).astype(int)

print("Predições (primeiras 10):", y_pred_binary[0][:10])
print("Reais (primeiras 10):", y_test.T[0][:10])

# Acurácia
accuracy = np.mean(y_pred_binary == y_test.T)
print(f"Acurácia no conjunto de teste: {accuracy * 100:.2f}%")
