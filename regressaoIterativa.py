import numpy as np
import matplotlib.pyplot as plt
import kagglehub
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from mlp_rn import MLP


# 1. Carregar dataset
print("📥 Carregando dataset...")
data_path = kagglehub.dataset_download(
    'nikhil7280/student-performance-multiple-linear-regression'
)
dataset = os.listdir(data_path)[0]
data_csv = pd.read_csv(os.path.join(data_path, dataset))

# Preparar features
data_processamento = data_csv[[
    'Hours Studied', 'Previous Scores', 'Extracurricular Activities',
    'Sleep Hours', 'Sample Question Papers Practiced'
]].copy()

data_processamento['Extracurricular Activities'] = \
    data_processamento['Extracurricular Activities'].map({'Yes': 1, 'No': 0})

X = data_processamento.values
y_original = data_csv['Performance Index'].values.reshape(-1, 1)

print(f"Dataset: {X.shape[0]} amostras, {X.shape[1]} features\n")


# 2. Normalizar dados

# Normalizar X
scaler_x = StandardScaler()
X_scaled = scaler_x.fit_transform(X)

# PARA REGRESSÃO: Escolha UMA das duas opções abaixo
print("\n Escolha o tipo de normalização para o target (y):")
print("   1. StandardScaler (para usar Identity ou ReLU na saída)")
print("   2. Normalização [-1, 1] (para usar Tanh na saída)")

while True:
    escolha_normalizacao = input("\nEscolha (1 ou 2): ").strip()
    if escolha_normalizacao in ['1', '2']:
        break
    print(" Escolha inválida! Digite 1 ou 2.")

if escolha_normalizacao == '1':
    # Opção 1: StandardScaler (Identity/ReLU)
    print(" Usando StandardScaler para y")
    scaler_y = StandardScaler()
    y_processed = scaler_y.fit_transform(y_original)
    
    def inverse_transform_y(y_scaled):
        return scaler_y.inverse_transform(y_scaled)
    
    print(" Recomendado: Use Identity ou ReLU na última camada\n")
else:
    # Opção 2: Normalização [-1, 1] (Tanh)
    print(" Usando normalização [-1, 1] para y")
    y_min, y_max = y_original.min(), y_original.max()
    y_processed = 2 * (y_original - y_min) / (y_max - y_min) - 1
    
    def inverse_transform_y(y_normalized):
        return (y_normalized + 1) * (y_max - y_min) / 2 + y_min
    
    print(" Recomendado: Use Tanh na última camada\n")


# Dividir treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_processed, test_size=0.2, random_state=42
)

print(f"✅ Treino: {X_train.shape[0]} | Teste: {X_test.shape[0]}\n")

# 3. Configurar MLP

mlp = MLP(
    layer_architecture=None,
    input_size=X_train.shape[1],
    learning_rate=0.01
)


# 4. Configurar hiperparâmetros
print("\n⚙️  HIPERPARÂMETROS")
print("─"*70)

while True:
    try:
        learning_rate = float(input("Taxa de aprendizado (recomendado: 0.01): "))
        if 0 < learning_rate < 1:
            mlp.learning_rate = learning_rate
            break
        print("Use um valor entre 0 e 1")
    except ValueError:
        print("Digite um número válido")

while True:
    try:
        epochs = int(input("Número de épocas (recomendado: 2000): "))
        if epochs > 0:
            break
        print("Use um número positivo")
    except ValueError:
        print("Digite um número inteiro")


# 5. Treinar
print("\n" + "="*70)
print("INICIANDO TREINAMENTO")
print("="*70 + "\n")

history = mlp.train(X_train.T, y_train.T, epochs=epochs, verbose=True)

# 6. Avaliar
print("\n" + "="*70)
print("📊 RESULTADOS FINAIS")
print("="*70)

# Predições
y_pred_scaled, _ = mlp.feedforward(X_test.T)

# Converter para escala original
if y_test.ndim == 1:
    y_test = y_test.reshape(-1, 1)

y_pred = inverse_transform_y(y_pred_scaled.T)
y_real = inverse_transform_y(y_test)

# Métricas
r2 = r2_score(y_real, y_pred)
mae = mean_absolute_error(y_real, y_pred)

print(f"\n📈 Métricas de Desempenho:")
print(f"   R² Score:  {r2:.4f} {'✅' if r2 > 0.7 else '⚠️'}")
print(f"   MAE:       {mae:.4f}")
print(f"   Loss:      {history['loss'][-1]:.6f}")

# Exemplos
print(f"\n🔍 Exemplos de Predições:")
print(f"{'Real':>8} | {'Predito':>8} | {'Erro':>8}")
print("-" * 30)
for i in range(min(10, len(y_real))):
    erro = abs(y_real[i][0] - y_pred[i][0])
    emoji = "✅" if erro < 5 else "⚠️" if erro < 10 else "❌"
    print(f"{y_real[i][0]:8.2f} | {y_pred[i][0]:8.2f} | {erro:8.2f} {emoji}")


# 7. Visualizações
print(" Gerando gráficos...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Análise de Regressão MLP', fontsize=16, fontweight='bold')

# Gráfico 1: Loss
ax1 = axes[0, 0]
ax1.plot(history["epochs"], history["loss"], linewidth=2, color='#2E86AB')
ax1.set_title("Evolução da Loss", fontsize=12, fontweight='bold')
ax1.set_xlabel("Épocas")
ax1.set_ylabel("Loss (MSE)")
ax1.grid(True, alpha=0.3)

final_loss = history["loss"][-1]
ax1.annotate(
    f'Final: {final_loss:.4f}',
    xy=(len(history["epochs"])-1, final_loss),
    xytext=(len(history["epochs"])*0.5, final_loss*1.5),
    arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
    fontsize=9, color='red'
)

# Gráfico 2: Predições vs Real
ax2 = axes[0, 1]
ax2.scatter(y_real, y_pred, alpha=0.6, color='#2E86AB', edgecolors='black', linewidth=0.5)
ax2.plot(
    [y_real.min(), y_real.max()],
    [y_real.min(), y_real.max()],
    'r--', lw=2, label='Predição Perfeita'
)
ax2.set_xlabel('Valores Reais')
ax2.set_ylabel('Valores Preditos')
ax2.set_title(f'Predições vs Real (R²={r2:.3f})', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Gráfico 3: Distribuição dos Erros
ax3 = axes[1, 0]
erros = (y_real - y_pred).flatten()
ax3.hist(erros, bins=30, color='#FF6B6B', alpha=0.7, edgecolor='black')
ax3.axvline(0, color='red', linestyle='--', linewidth=2, label='Erro Zero')
ax3.set_xlabel('Erro (Real - Predito)')
ax3.set_ylabel('Frequência')
ax3.set_title('Distribuição dos Erros', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Gráfico 4: Erros Absolutos
ax4 = axes[1, 1]
erros_abs = np.abs(erros)
ax4.scatter(range(len(erros_abs)), erros_abs, alpha=0.6, color='#4ECDC4', edgecolors='black', linewidth=0.5)
ax4.axhline(mae, color='red', linestyle='--', linewidth=2, label=f'MAE={mae:.2f}')
ax4.set_xlabel('Índice da Amostra')
ax4.set_ylabel('Erro Absoluto')
ax4.set_title('Erros Absolutos por Amostra', fontsize=12, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analise_regressao_mlp.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Gráfico salvo: analise_regressao_mlp.png")
print("\n🎓 Análise completa!")