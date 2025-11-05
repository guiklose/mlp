import numpy as np

weights = {}
bias = {}

# Coleta informações da arquitetura da rede
def build_network():
  print("Neural Network Configuration\n")
  num_layers = int(input("Número de Camadas?\n"))
  layer_architecture = []

  for i in range(num_layers):
    print(f"Especifique a Camada {i+1}")
    neuron_count = int(input("Neuronios na camada: \n"))

    activation_func = input("Função de Ativação?\n").strip().lower()

    if i == num_layers - 1:
      cost_func = input("Função de Custo?\n").strip().lower()
    else:
      cost_func = None

    layer_architecture.append({
      "layer": i + 1,
      "neuron_count": neuron_count,
      "activation_func": activation_func,
      "cost_func": cost_func
    })

  print("Rede Neural: \n")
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

# Função Identidade
def identity(Z):
  return Z


# Usar Z e Função de ativação no neuronio para feedforward (esse nome pode melhorar lol)
def feedforward(attributes, weights, biases, activation_function):
  # Carrega nova saída de attributos para a próxima layer.
  y = attributes

  cache = {"A0": attributes}

  for l in range(1, len(weights) + 1):
    print(f"Layer {l} → W{weights[f'pesos_camada{l}'].shape}, b{bias[f'bias_camada{l}'].shape}")
    print('weights[l]: ', weights[f"pesos_camada{l}"])
    print('biases[l]: ', biases[f"bias_camada{l}"])
    print('attributes: ', attributes)

    sum = Z(weights[f"pesos_camada{l}"], biases[f"bias_camada{l}"], y)
    y = activation_function(sum)
    cache[f"Z{l}"] = sum
    cache[f"A{l}"] = y

  return y, cache



layer_architecture = build_network()
start_random_weights(layer_architecture, 3)
prediction, cache = feedforward([0.1, 0.2, 0.3], weights, bias, identity)

print('prediction: ', prediction)
print('cache: ', cache)