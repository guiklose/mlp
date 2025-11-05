import numpy as np

weights = {}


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
def start_random_weights(layer_architecture):
  for layer in layer_architecture:
    layer_index = layer['layer'] - 1

    print('layer_index: ', layer_index)

    input_size = layer_architecture[layer_index - 1]['neuron_count']
    output_size = layer_architecture[layer_index]['neuron_count']

    # Instanciar pesos e bias aleatorias para salvar para uso futuro
    weights[f"pesos_camada{layer_index + 1}"] = np.random.randn(output_size, input_size)  * 0.01
    weights[f"bias_camada{layer_index + 1}"] = np.zeros((output_size, 1))

  print('params: ', weights)


layer_architecture = build_network()
start_random_weights(layer_architecture)
