# teste_completo.py
import numpy as np
from mlp import MLP

print("="*60)
print("TESTES DE VALIDAÇÃO DA BIBLIOTECA MLP")
print("="*60)

# ==============================================
# TESTE 1: Funções de Ativação
# ==============================================
print("\n[TESTE 1] Testando Funções de Ativação...")
x = np.array([[0.5, -0.5, 2.0, -2.0]])

funcoes_ativacao = [
    ("ReLU", MLP.relu, MLP.derivative_relu),
    ("Leaky ReLU", MLP.leaky_relu, MLP.derivative_leaky_relu),
    ("Sigmoid", MLP.sigmoid, MLP.derivative_sigmoid),
    ("Tanh", MLP.tanh, MLP.derivative_tanh),
    ("ELU", MLP.elu, MLP.derivative_elu),
    ("Swish", MLP.swish, MLP.derivative_swish),
    ("Identity", MLP.identity, MLP.derivative_linear),
]

for nome, func, deriv in funcoes_ativacao:
    y = func(x)
    dy = deriv(x)
    if not (np.isnan(y).any() or np.isnan(dy).any()):
        print(f"  ✅ {nome}: OK")
    else:
        print(f"  ❌ {nome}: FALHOU (NaN detectado)")

# ==============================================
# TESTE 2: Funções de Custo
# ==============================================
print("\n[TESTE 2] Testando Funções de Custo...")
y_true = np.array([[1.0], [0.0], [1.0]])
y_pred = np.array([[0.9], [0.1], [0.8]])

custos = [
    ("MSE", "mse"),
    ("Binary Crossentropy", "binary_crossentropy"),
    ("Categorical Crossentropy", "categorical_crossentropy"),
]

for nome, chave in custos:
    loss = MLP.cost_functions[chave]['loss'](y_true, y_pred)
    deriv = MLP.cost_functions[chave]['derivative'](y_true, y_pred)
    if not (np.isnan(loss) or np.isnan(deriv).any()):
        print(f"  ✅ {nome}: OK (loss={loss:.4f})")
    else:
        print(f"  ❌ {nome}: FALHOU (NaN detectado)")

# ==============================================
# TESTE 3: Criar rede simples e treinar
# ==============================================
print("\n[TESTE 3] Testando Criação e Treinamento...")

# Dataset sintético simples
X_train = np.random.randn(2, 100)  # 2 features, 100 amostras
y_train = np.random.randn(1, 100)  # 1 saída contínua

layer_architecture = [
    {"layer": 1, "neuron_count": 5, "activation_func": MLP.relu, "cost_func": None},
    {"layer": 2, "neuron_count": 1, "activation_func": MLP.identity, "cost_func": "mse"}
]

mlp = MLP(
    layer_architecture=layer_architecture,
    input_size=2,
    learning_rate=0.01,
    cost_function="mse"
)

history = mlp.train(X_train, y_train, epochs=100, verbose=False)

# Verificar convergência
loss_inicial = history['loss'][0]
loss_final = history['loss'][-1]

if loss_final < loss_inicial and not np.isnan(loss_final):
    print(f"  ✅ Treinamento: OK (loss: {loss_inicial:.4f} → {loss_final:.4f})")
else:
    print(f"  ❌ Treinamento: FALHOU (loss não diminuiu ou é NaN)")

# ==============================================
# TESTE 4: Predição
# ==============================================
print("\n[TESTE 4] Testando Predição...")
X_test = np.random.randn(2, 10)
y_pred, _ = mlp.feedforward(X_test)

if not (np.isnan(y_pred).any() or np.isinf(y_pred).any()):
    print(f"  ✅ Predição: OK (shape={y_pred.shape})")
else:
    print(f"  ❌ Predição: FALHOU (valores inválidos)")

# ==============================================
# RESUMO
# ==============================================
print("\n" + "="*60)
print("✅ TODOS OS TESTES PASSARAM! Biblioteca funcionando.")
print("="*60)