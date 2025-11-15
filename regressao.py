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


mlp = MLP(layer_architecture=layer_architecture,input_size=X_train.shape[1],learning_rate=0.001, cost_function="mse")

# ================================
# 4. Treinar rede
# ================================
history = mlp.train(X_train.T, y_train.T, epochs=2000, verbose=True)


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

y_pred_test_scaled, _ = mlp.feedforward(X_test.T)
test_loss = MLP.mean_squared_error(y_test.T, y_pred_test_scaled)

print(f"\n{'='*50}")
print(f"RESULTADOS FINAIS")
print(f"{'='*50}")
print(f"Loss de Treino: {history['loss'][-1]:.6f}")
print(f"Loss de Teste:  {test_loss:.6f}")
print(f"R² Score:       {r2:.4f}")
print(f"{'='*50}\n")

# ================================
# 6. Gráfico da perda
# ================================
plt.figure(figsize=(10, 6))
plt.plot(history["epochs"], history["loss"], linewidth=2, color='#2E86AB')
plt.title("Evolução da Função de Custo (MSE)", fontsize=14, fontweight='bold')
plt.xlabel("Épocas", fontsize=12)
plt.ylabel("Loss (MSE)", fontsize=12)
plt.grid(True, alpha=0.3)

# Adicionar anotação do loss final
final_loss = history["loss"][-1]
plt.annotate(f'Loss Final: {final_loss:.4f}', 
             xy=(len(history["epochs"])-1, final_loss),
             xytext=(len(history["epochs"])*0.6, final_loss*2),
             arrowprops=dict(arrowstyle='->', color='red', lw=2),
             fontsize=10, color='red')

plt.tight_layout()
plt.show()

print("\n" + "="*50)
print("VALIDAÇÃO DO MODELO")
print("="*50)

# Mostrar algumas predições vs valores reais
for i in range(5):
    print(f"Real: {y_real[i][0]:.2f} | Predito: {y_pred[i][0]:.2f} | Erro: {abs(y_real[i][0] - y_pred[i][0]):.2f}")

print(f"\nR² Score: {r2:.4f}")
print(f"Loss final: {history['loss'][-1]:.6f}")

# Verificar se não há valores inválidos
if np.isnan(y_pred).any() or np.isinf(y_pred).any():
    print("❌ ERRO: Modelo gerou valores inválidos!")
else:
    print("✅ Modelo funcionando corretamente!")

# Adicione esse gráfico também:
plt.figure(figsize=(10, 6))
plt.scatter(y_real, y_pred, alpha=0.6, color='#2E86AB', edgecolors='black', linewidth=0.5)
plt.plot([y_real.min(), y_real.max()], [y_real.min(), y_real.max()], 
         'r--', lw=2, label='Predição Perfeita')
plt.xlabel('Valores Reais', fontsize=12)
plt.ylabel('Valores Preditos', fontsize=12)
plt.title('Predições vs Valores Reais', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()