import numpy as np
import matplotlib.pyplot as plt
import kagglehub
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from mlp import MLP


# ================================
# 1. Carregar dataset do Kaggle
# ================================
data_path = kagglehub.dataset_download(
    'nikhil7280/student-performance-multiple-linear-regression'
)
dataset = os.listdir(data_path)[0]
data_csv = pd.read_csv(os.path.join(data_path, dataset))


# ================================
# 2. Pré-processamento
# ================================
data_processamento = data_csv[['Hours Studied',
              'Previous Scores',
              'Extracurricular Activities',
              'Sleep Hours',
              'Sample Question Papers Practiced']].copy()

# Converter Yes/No para 1/0
data_processamento['Extracurricular Activities'] = data_processamento['Extracurricular Activities'].map({'Yes': 1, 'No': 0})

data_processado = data_processamento.values
y = data_csv['Performance Index'].values.reshape(-1, 1)   # saída contínua

print(y)
# Normalizar entradas (importantíssimo)
scaler_x = StandardScaler()
X_scaled = scaler_x.fit_transform(data_processado)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y)


# Dividir treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)


# ================================
# 3. Arquitetura da sua MLP
# ================================
"""
REQUIRED PARA REGRESSÃO:
- Ocultas: ReLU
- Saída: identity
- Custo: mse
"""

layer_architecture = [
    {"layer": 1, "neuron_count": 10, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 2, "neuron_count": 10, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 3, "neuron_count": 1,  "activation_func": MLP.identity, "cost_func": "mse"},
]


mlp = MLP(layer_architecture=layer_architecture,input_size=X_train.shape[1],learning_rate=0.01, cost_function="mse")

# ================================
# 4. Treinar rede
# ================================
history = mlp.train(X_train.T, y_train.T, epochs=500, verbose=True)


# ================================
# 5. Predição e métricas
# ================================
y_pred_scaled, _ = mlp.feedforward(X_test.T)

# Inverter normalização para avaliar corretamente
y_pred = scaler_y.inverse_transform(y_pred_scaled.T)
y_real = scaler_y.inverse_transform(y_test)


# Calcular R²
r2 = r2_score(y_real, y_pred)

print("\nR² no conjunto de teste:", r2)


# ================================
# 6. Gráfico da perda
# ================================
plt.plot(history["epochs"], history["loss"])
plt.title("Evolução da Função de Custo (MSE)")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.show()
