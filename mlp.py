import numpy as np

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
def initialize(layer_architecture):
  for layer in layer_architecture:
    print(f"Layer {layer['layer']}: {layer['neuron_count']} neurons | Activation: {layer['activation_func']} | Cost: {layer['cost_func']}")

layer_architecture = build_network()
initialize(layer_architecture)
