import numpy as np

weights = {}
bias = {}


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
        print(f"Layer {l} → W{weights[f'pesos_camada{l}'].shape}, b{bias[f'bias_camada{l}'].shape}")
        print(f'weights[{l}]: ', weights[f"pesos_camada{l}"])
        print(f'biases[{l}]: ', biases[f"bias_camada{l}"])
        print('attributes: ', attributes)
        print(f'Function for layer {l}: ', layer_architecture[l - 1]['activation_func'])

        sum = Z(weights[f"pesos_camada{l}"], biases[f"bias_camada{l}"], y)
        y = layer_architecture[l - 1]['activation_func'](sum)
        cache[f"Z{l}"] = sum
        cache[f"A{l}"] = y

    return y, cache


layer_architecture = build_network()
start_random_weights(layer_architecture, 3)
prediction, cache = feedforward([0.1, 0.2, 0.3], weights, bias, layer_architecture)

print('prediction: ', prediction)
print('cache: ', cache)
