import numpy as np
import matplotlib.pyplot as plt


# Funcoes de Ativacao
# Unidade Linear Retificada
def relu(z):
    return np.maximum(0.0, z)


def derivative_relu(x):
    return (x > 0.0).astype(float)

# Unidade Linear Retificada com Vazamento, Evita que neuronios Morram
def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)

def derivative_leaky_relu(x, alpha=0.01):
    dz = np.ones_like(x)
    dz[x < 0] = alpha
    return dz

# Logistica
def sigmoid(z):
    z = np.clip(z, -200, 200)  # Limita valores extremos p/ evitar overflow
    return 1.0 / (1.0 + np.exp(-z))


def derivative_sigmoid(x):
    s = sigmoid(x)
    return s * (1.0 - s)


# tangente Hiperbolica
def tanh(z):
    return np.tanh(z)


def derivative_tanh(x):
    t = np.tanh(x)
    return 1.0 - t ** 2


# Exponential Linear Unit similar ao Relu mas mantem negativos uteis
def elu(z, alpha=1.0):
    return np.where(z >= 0, z, alpha * (np.exp(z) - 1))


def derivative_elu(x, alpha=1.0):
    return np.where(x >= 0, 1, alpha * np.exp(x))


# ajusta a entrada com a sigmoid
def swish(z):
    return z * sigmoid(z)


def derivative_swish(x):
    s = sigmoid(x)
    return s + x * s * (1 - s)


def derivative_linear(x):
    return np.ones_like(x)


def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))  # Para evitar overflow
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# Função Identidade
def identity(Z):
    return Z

# FUNÇÕES DE CUSTO #
# Erro Quadrático Médio
def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mse_derivative(y_true, y_pred):
    return 2 * (y_pred - y_true) / y_true.size

# Entropia Cruzada Binária
def binary_crossentropy(y_true, y_pred):
    epsilon = 1e-15  # Evita log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def binary_crossentropy_derivative(y_true, y_pred):
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -(y_true / y_pred - (1 - y_true) / (1 - y_pred)) / y_true.size

def categorical_crossentropy(y_true, y_pred):
    """Entropia Cruzada Categórica"""
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.sum(y_true * np.log(y_pred))

def categorical_crossentropy_derivative(y_true, y_pred):
    """Derivada da Entropia Cruzada Categórica (com softmax)"""
    # Quando usa softmax + categorical crossentropy, a derivada simplifica para:
    return y_pred - y_true

# Mapeamento de funções de custo
cost_functions = {
    'mse': {
        'loss': mean_squared_error,
        'derivative': mse_derivative
    },
    'binary_crossentropy': {
        'loss': binary_crossentropy,
        'derivative': binary_crossentropy_derivative
    },
    'categorical_crossentropy': {
        'loss': categorical_crossentropy,
        'derivative': categorical_crossentropy_derivative
    }
}

# Mapeamento de funções de ativação possíveis
activation_options = {
  "1": { 'name': 'relu', 'exec_func': relu },
  "2": { 'name': 'leaky_relu', 'exec_func': leaky_relu },
  "3": { 'name': 'sigmoid', 'exec_func': sigmoid },
  "4": { 'name': 'tanh', 'exec_func': tanh },
  "5": { 'name': 'elu', 'exec_func': elu },
  "6": { 'name': 'swish', 'exec_func': swish },
  "7": { 'name': 'identity', 'exec_func': identity },
}


# Coleta informações da arquitetura da rede
def build_network():
    print("Neural Network Configuration\n")
    num_layers = int(input("Número de Camadas?\n"))
    layer_architecture = []

    print("\nFunções de Ativação Disponíveis:")

    for key, info in activation_options.items():
        print(f"{key}. {info['name']}")

    for i in range(num_layers):
        print(f"\n--- Camada {i+1} ---")
        neuron_count = int(input("Número de neurônios: "))

        # Força o usuário a escolher uma função de ativação válida
        while True:
            choice = input("Escolha a função de ativação (1-7): ").strip()
            if choice in activation_options:
                activation_func = activation_options[choice]['exec_func']
            else:
                print("⚠️ Escolha inválida! Selecione um número entre 1 e 7.")
                continue

            # Só a última camada pede a função de custo
            if i == num_layers - 1:
                cost_func = input("Função de Custo? ").strip().lower()
            else:
                cost_func = None

            layer_architecture.append({
              "layer": i + 1,
              "neuron_count": neuron_count,
              "activation_func": activation_func,
              "cost_func": cost_func
            })

            break

    print("\nRede Neural Configurada\n")
    for layer in layer_architecture:
      print(layer)

    return layer_architecture


# Carrega parâmetros da rede
def start_random_weights(layer_architecture, input_size):
    for layer in layer_architecture:
        layer_index = layer['layer'] - 1

        print('layer_index: ', layer_index)

        # If it's the first layer, use the provided input size
        if layer_index == 0:
            input_size = input_size
        else:
            input_size = layer_architecture[layer_index - 1]['neuron_count']

        output_size = layer_architecture[layer_index]['neuron_count']

        # Instanciar pesos e bias aleatorias para salvar para uso futuro
        weights[f"pesos_camada{layer_index + 1}"] = np.random.randn(output_size, input_size) * 0.01
        bias[f"bias_camada{layer_index + 1}"] = np.zeros((output_size, 1))
       # Para ReLU, use:
       # #weights[f"pesos_camada{layer_index + 1}"] = np.random.randn(output_size, input_size) * np.sqrt(2.0 / input_size)

    print('weights: ', weights)
    print('bias: ', bias)


# Função Z
def Z(local_weights, local_bias, local_attributes):
    result = np.dot(local_weights, local_attributes) + local_bias
    return result


# Usar Z e Função de ativação no neuronio para feedforward (esse nome pode melhorar lol)
def feedforward(attributes, weights, biases, layer_architecture):
    # Carrega nova saída de attributos para a próxima layer.
    y = attributes

    cache = {"A0": attributes}

    for l in range(1, len(weights) + 1):
        # print(f"Layer {l} → W{weights[f'pesos_camada{l}'].shape}, b{bias[f'bias_camada{l}'].shape}")
        # print(f'weights[{l}]: ', weights[f"pesos_camada{l}"])
        # print(f'biases[{l}]: ', biases[f"bias_camada{l}"])
        # print('attributes: ', attributes)
        # print(f'Function for layer {l}: ', layer_architecture[l - 1]['activation_func'])

        sum = Z(weights[f"pesos_camada{l}"], biases[f"bias_camada{l}"], y)
        y = layer_architecture[l - 1]['activation_func'](sum)
        cache[f"Z{l}"] = sum
        cache[f"A{l}"] = y

    return y, cache

def backpropagation(cache, weights, bias, layer_architecture, y_true, y_pred, cost_derivative):
    """
    Calcula os gradientes usando backpropagation
    Args:
        cache: dicionário com Z e A de cada camada (do feedforward)
        weights: dicionário com pesos de cada camada
        bias: dicionário com bias de cada camada
        layer_architecture: lista com configuração das camadas
        y_true: valor real/esperado
        y_pred: predição da rede
        cost_derivative: função derivada do custo
    Returns:
        grads: dicionário com gradientes dW e dbias de cada camada
    """
    grads = {}
    num_layer = len(layer_architecture)  # Número total de camadas

    # Garantir que y_true e y_pred sejam matrizes coluna
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    # Inicio: ERRO NA CAMADA DE SAÍDA
    # Derivada da função de custo
    dE_dA = cost_derivative(y_true, y_pred)

    # Pegar a função de ativação da última camada
    output_activation = layer_architecture[num_layer - 1]['activation_func']

    # Derivada da ativação da última camada
    Z_output = cache[f"Z{num_layer}"]
    dA_dZ = get_activation_derivative(output_activation, Z_output)

    # Erro na última camada (combinando custo + ativação)
    dE_dZ = dE_dA * dA_dZ

    # 2. BACKPROPAGATION CAMADA POR CAMADA
    for l in reversed(range(1, num_layer + 1)):
        # Ativação da camada anterior
        Activacion_prev = cache[f"A{l-1}"]

        # 2.1 GRADIENTES DOS PESOS E BIAS
        # dE/dW = dE/dZ @ A_prev^T
        grads[f"dW{l}"] = np.dot(dE_dZ, Activacion_prev.T)
        # dE/db = sum(dE/dZ) - soma ao longo dos exemplos (se batch)
        grads[f"db{l}"] = np.sum(dE_dZ, axis=1, keepdims=True)  

        # 2.2 PROPAGAR ERRO PARA CAMADA ANTERIOR
        if l > 1:  # Não precisa calcular para a camada de entrada
            # dE/dA_prev = W^T @ dE/dZ
            W = weights[f"pesos_camada{l}"]
            dE_dA_prev = np.dot(W.T, dE_dZ)
            # Derivada da ativação da camada anterior
            Z_prev = cache[f"Z{l-1}"]
            activation_prev = layer_architecture[l - 2]['activation_func']
            dA_dZ_prev = get_activation_derivative(activation_prev, Z_prev)

            # Erro para próxima iteração
            dE_dZ = dE_dA_prev * dA_dZ_prev  # Shape: (n_inputs, 1)

    return grads

def update_parameters(weights, bias, grads, learning_rate):
    """
    Atualiza pesos usando gradiente descendente
    """
    length_weight = len(weights)

    for l in range(1, length_weight + 1):
        # Atualizar PESOS
        weights[f"pesos_camada{l}"] -= learning_rate * grads[f"dW{l}"]
        # Atualizar BIAS
        bias[f"bias_camada{l}"] -= learning_rate * grads[f"db{l}"]

    return weights, bias

def get_activation_derivative(activation_func, Z):
    """
    Retorna a derivada da função de ativação aplicada em Z
    Args:
        activation_func: função de ativação
        Z: valores de entrada da função de ativação
    Returns:
        derivada: valores da derivada
    """
    func_name = activation_func.__name__

    derivative_map = {
        'relu': derivative_relu,
        'leaky_relu': derivative_leaky_relu,
        'sigmoid': derivative_sigmoid,
        'tanh': derivative_tanh,
        'elu': derivative_elu,
        'swish': derivative_swish,
        'identity': derivative_linear,
        'softmax': lambda x: np.ones_like(x)  # Tratamento especial para softmax
    }

    if func_name in derivative_map:
        return derivative_map[func_name](Z)
    else:
        raise ValueError(f"Derivada não encontrada para função: {func_name}")

def train(X_train, y_train, weights, bias, layer_architecture, 
          learning_rate=0.01, epochs=1000, cost_function='mse'):

    loss_func = cost_functions[cost_function]['loss']
    loss_derivative = cost_functions[cost_function]['derivative']

    history = {'epochs': [], 'loss': []}

    # Garantir formato
    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)
    if y_train.ndim == 1:
        y_train = y_train.reshape(-1, 1)

    for epoch in range(epochs):
        # ===== 1. FORWARD PASS =====
        y_pred, cache = feedforward(X_train, weights, bias, layer_architecture)

        # ===== 2. CALCULAR ERRO =====
        loss = loss_func(y_train, y_pred)
        history['loss'].append(loss)
        history['epochs'].append(epoch)

        # ===== 3. BACKWARD PASS =====
        grads = backpropagation(cache, weights, bias, layer_architecture, 
                        y_train, y_pred, loss_derivative)

        # ===== 4. ATUALIZAR PESOS =====
        weights, bias = update_parameters(weights, bias, grads, learning_rate)

        if epoch % 100 == 0:
            print(f"Época {epoch}/{epochs} - Loss: {loss:.6f}")

    return weights, bias, history

# ===== EXEMPLO: PORTA OR =====
if __name__ == "__main__":
    print("="*50)
    print("TREINANDO REDE NEURAL PARA PORTA LÓGICA OR")
    print("Baseado no Slide 19-21 do material")
    print("="*50)

    # Dados 
    X_train = np.array([[0, 0, 1, 1],  # x1
                        [0, 1, 0, 1]]) # x2
    y_train = np.array([[0, 1, 1, 1]]) # OR

    print("\nDados de Treino (Tabela Verdade OR):")
    print("x1 | x2 | y")
    print("-----------")
    for i in range(4):
        print(f" {X_train[0,i]} |  {X_train[1,i]} | {y_train[0,i]}")

    # Arquitetura da rede
    layer_architecture = [
        {
            "layer": 1,
            "neuron_count": 3,
            "activation_func": relu,
            "cost_func": None
        },
        {
            "layer": 2,
            "neuron_count": 1,
            "activation_func": sigmoid,
            "cost_func": "mse"
        }
    ]

    print("\n📊 Arquitetura da Rede:")
    print("Entrada: 2 neurônios (x1, x2)")
    print("Camada Oculta: 3 neurônios (ReLU)")
    print("Saída: 1 neurônio (Sigmoid)")

    # Inicializar pesos
    weights = {}
    bias = {}
    input_size = 2
    learning_rate=0.1
    epochs=1000
    start_random_weights(layer_architecture, input_size)

    # Treinar
    print("\n🚀 Iniciando Treinamento...\n")
    weights_trained, bias_trained, history = train(
        X_train, y_train,
        weights, bias,
        layer_architecture,
        learning_rate,
        epochs,
        cost_function='mse',
    )

    # Testar
    print("\n" + "="*50)
    print("TESTANDO A REDE TREINADA")
    print("="*50)

    test_cases = [
        ([0, 0], "0 OR 0 = 0"),
        ([0, 1], "0 OR 1 = 1"),
        ([1, 0], "1 OR 0 = 1"),
        ([1, 1], "1 OR 1 = 1")
    ]

    print("\nResultados:")
    for inputs, description in test_cases:
        X_test = np.array(inputs).reshape(-1, 1)
        prediction, _ = feedforward(X_test, weights_trained, bias_trained, layer_architecture)
        
        # Interpretação: >0.5 = 1, <=0.5 = 0
        pred_class = 1 if prediction[0,0] > 0.5 else 0
        expected = int(description[-1])
        result = "✅ Correto" if pred_class == expected else "❌ Errado"
        
        print(f"{description} → Predição: {prediction[0,0]:.4f} (classe {pred_class}) {result}")

    # Plotar curva de aprendizado
    try:
        plt.figure(figsize=(10, 6))
        
        # 1. PLOTAR A LINHA
        plt.plot(history['epochs'], history['loss'], 
                linewidth=2, color='blue', label='Loss')
        
        # 2. CONFIGURAR EIXOS E TÍTULO
        plt.xlabel('Época', fontsize=12)
        plt.ylabel('Loss (MSE)', fontsize=12)
        plt.title('Curva de Aprendizado - Porta OR (Slide 19-21)', 
                fontsize=14, fontweight='bold')
        
        # 3. ADICIONAR GRADE
        plt.grid(True, alpha=0.3)
        
        # 4. ESCALA LOGARÍTMICA (opcional - remove se não quiser)
        plt.yscale('log')
        
        # 5. ADICIONAR ANOTAÇÕES (ANTES DE SALVAR!)
        plt.text(0.05, 0.95, 
                f'Learning Rate: {learning_rate}\nÉpocas: {epochs}\nLoss Final: {history["loss"][-1]:.6f}', 
                transform=plt.gca().transAxes, 
                verticalalignment='top',
                fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
        
        # 6. AJUSTAR LAYOUT
        plt.tight_layout()
        
        # 7. SALVAR (ANTES DO SHOW!)
        plt.savefig('learning_curve_OR.png', dpi=150, bbox_inches='tight')
        print("\n📊 Gráfico salvo como 'learning_curve_OR.png'")
        
        # 8. MOSTRAR (por último)
        plt.show()
        
    except Exception as e:
        print(f"\n⚠️ Erro ao criar gráfico: {e}")

    print("\n✅ Treinamento concluído com sucesso!")
    
    # Estatísticas finais
    print("\n📈 Estatísticas Finais:")
    print(f"Loss Inicial: {history['loss'][0]:.6f}")
    print(f"Loss Final: {history['loss'][-1]:.6f}")
    print(f"Redução do Loss: {(1 - history['loss'][-1]/history['loss'][0])*100:.2f}%")


# layer_architecture = build_network()
# start_random_weights(layer_architecture, 3)
# # matrizcoluna -> correção para corrigir o calculo de matriz
# # prediction, cache = feedforward([0.1, 0.2, 0.3], weights, bias, layer_architecture)
# matriz = np.array([[0.1], [0.2], [0.3]])
# prediction, cache = feedforward(matriz, weights, bias, layer_architecture)
# print('prediction: ', prediction)
# print('cache: ', cache)
