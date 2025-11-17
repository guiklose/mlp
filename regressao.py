import numpy as np
import matplotlib.pyplot as plt
import kagglehub
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from mlp import MLP


# Carregar dataset do Kaggle
data_path = kagglehub.dataset_download(
    'nikhil7280/student-performance-multiple-linear-regression'
)
dataset = os.listdir(data_path)[0]
data_csv = pd.read_csv(os.path.join(data_path, dataset))


# Pré-processamento
data_processamento = data_csv[['Hours Studied',
              'Previous Scores',
              'Extracurricular Activities',
              'Sleep Hours',
              'Sample Question Papers Practiced']].copy()

# Converter Yes/No para 1/0
data_processamento['Extracurricular Activities'] = \
    data_processamento['Extracurricular Activities'].map({'Yes': 1, 'No': 0})

X = data_processamento.values
y_original = data_csv['Performance Index'].values.reshape(-1, 1)


# 3. Arquitetura da MLP
layer_architecture = [
    {"layer": 1, "neuron_count": 100, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 2, "neuron_count": 80, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 3, "neuron_count": 3, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 4, "neuron_count": 1,  "activation_func": MLP.identity, "cost_func": "mse"},
]

mlp = MLP(
    layer_architecture=layer_architecture,
    input_size=X.shape[1],
    learning_rate=0.001,
    cost_function="mse",
    patience=80,      # espera 80 épocas sem melhora
    min_delta=1e-6    # melhora mínima
)
# 4. Normalização
last_activation = layer_architecture[-1]["activation_func"].__name__
print(f"➡ Ativação da saída: {last_activation}")

# Normalizar X sempre
scaler_x = StandardScaler()
X_scaled = scaler_x.fit_transform(X)

# Normalização automática de y
if last_activation in ["identity", "relu"]:
    scaler_y = StandardScaler()
    y_processed = scaler_y.fit_transform(y_original)
    
    def inverse_transform_y(y_scaled):
        return scaler_y.inverse_transform(y_scaled)


# Dividir treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_processed, test_size=0.2, random_state=42
)

# 5. Treinar rede
history = mlp.train(X_train.T, y_train.T, epochs=2000, verbose=True)


# 6. Predição e métricas
y_pred_scaled, _ = mlp.feedforward(X_test.T)

# Desnormalizar
y_pred = inverse_transform_y(y_pred_scaled.T)
y_real = inverse_transform_y(y_test)

# Calcular R²
r2 = r2_score(y_real, y_pred)

print("\nR² no conjunto de teste:", r2)

# Loss no teste (ainda na escala normalizada)
y_pred_test_scaled, _ = mlp.feedforward(X_test.T)
test_loss = MLP.mean_squared_error(y_test.T, y_pred_test_scaled)


print(f"\n{'='*50}")
print("RESULTADOS FINAIS")
print(f"{'='*50}")
print(f"Loss de Treino: {history['loss'][-1]:.6f}")
print(f"Loss de Teste:  {test_loss:.6f}")
print(f"R² Score:       {r2:.4f}")
print(f"{'='*50}\n")


# 7. Gráfico da perda
plt.figure(figsize=(10, 6))
plt.plot(history["epochs"], history["loss"], linewidth=2, color='#2E86AB')
plt.title("Evolução da Função de Custo (MSE)", fontsize=14, fontweight='bold')
plt.xlabel("Épocas", fontsize=12)
plt.ylabel("Loss (MSE)", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


print("\n" + "="*50)
print("VALIDAÇÃO DO MODELO")
print("="*50)

for i in range(5):
    print(f"Real: {y_real[i][0]:.2f} | Predito: {y_pred[i][0]:.2f} | "
          f"Erro: {abs(y_real[i][0] - y_pred[i][0]):.2f}")

print(f"\nR² Score: {r2:.4f}")
print(f"Loss final: {history['loss'][-1]:.6f}")


# 8. Gráfico Predições vs Reais

plt.figure(figsize=(10, 6))
plt.scatter(y_real, y_pred, alpha=0.6, color='#2E86AB', edgecolors='black', linewidth=0.5)
plt.plot([y_real.min(), y_real.max()], [y_real.min(), y_real.max()],
         'r--', lw=2, label='Predição Perfeita')
plt.xlabel('Valores Reais')
plt.ylabel('Valores Preditos')
plt.title('Predições vs Valores Reais', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
