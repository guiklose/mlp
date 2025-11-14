import numpy as np
import matplotlib.pyplot as plt


class MLP:
    def __init__(self, layer_architecture, input_size, learning_rate=0.01, cost_function='mse'):
        self.layer_architecture = layer_architecture
        self.learning_rate = learning_rate
        self.cost_function = cost_function
        self.weights = {}
        self.bias = {}
        self.start_random_weights(input_size)


# Funcoes de Ativacao
# Unidade Linear Retificada
    @staticmethod
    def relu(z):
        return np.maximum(0.0, z)


    @staticmethod
    def derivative_relu(x):
        return (x > 0.0).astype(float)


    # Unidade Linear Retificada com Vazamento, Evita que neuronios Morram
    @staticmethod
    def leaky_relu(z, alpha=0.01):
        return np.where(z > 0, z, alpha * z)


    @staticmethod
    def derivative_leaky_relu(x, alpha=0.01):
        dz = np.ones_like(x)
        dz[x < 0] = alpha
        return dz


    # Logistica
    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -200, 200)  # Limita valores extremos p/ evitar overflow
        return 1.0 / (1.0 + np.exp(-z))


    @staticmethod
    def derivative_sigmoid(x):
        s = MLP.sigmoid(x)
        return s * (1.0 - s)


    @staticmethod
    # tangente Hiperbolica
    def tanh(z):
        return np.tanh(z)


    @staticmethod
    def derivative_tanh(x):
        t = np.tanh(x)
        return 1.0 - t ** 2


    @staticmethod
    # Exponential Linear Unit similar ao Relu mas mantem negativos uteis
    def elu(z, alpha=1.0):
        return np.where(z >= 0, z, alpha * (np.exp(z) - 1))


    @staticmethod
    def derivative_elu(x, alpha=1.0):
        return np.where(x >= 0, 1, alpha * np.exp(x))


    @staticmethod
    # ajusta a entrada com a sigmoid
    def swish(z):
        return z * MLP.sigmoid(z)


    @staticmethod
    def derivative_swish(x):
        s = MLP.sigmoid(x)
        return s + x * s * (1 - s)


    @staticmethod
    def derivative_linear(x):
        return np.ones_like(x)


    @staticmethod
    def softmax(z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))  # Para evitar overflow
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)


    @staticmethod
    # Função Identidade
    def identity(Z):
        return Z


    # FUNÇÕES DE CUSTO #
    @staticmethod
    # Erro Quadrático Médio
    def mean_squared_error(y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)


    @staticmethod
    def mse_derivative(y_true, y_pred):
        return 2 * (y_pred - y_true) / y_true.size


    @staticmethod
    # Entropia Cruzada Binária
    def binary_crossentropy(y_true, y_pred):
        epsilon = 1e-15  # Evita log(0)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


    @staticmethod
    def binary_crossentropy_derivative(y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -(y_true / y_pred - (1 - y_true) / (1 - y_pred)) / y_true.size


    @staticmethod
    def categorical_crossentropy(y_true, y_pred):
        """Entropia Cruzada Categórica"""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.sum(y_true * np.log(y_pred))


    @staticmethod
    def categorical_crossentropy_derivative(y_true, y_pred):
        """Derivada da Entropia Cruzada Categórica (com softmax)"""
        # Quando usa softmax + categorical crossentropy, a derivada simplifica para:
        return y_pred - y_true


    # Mapeamento de funções de custo
    cost_functions = {
        'mse': {
            'loss': mean_squared_error.__func__,
            'derivative': mse_derivative.__func__
        },
        'binary_crossentropy': {
            'loss': binary_crossentropy.__func__,
            'derivative': binary_crossentropy_derivative.__func__
        },
        'categorical_crossentropy': {
            'loss': categorical_crossentropy.__func__,
            'derivative': categorical_crossentropy_derivative.__func__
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
    def build_network(self):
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
                    print("Escolha inválida! Selecione um número entre 1 e 7.")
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
    def start_random_weights(self, input_size):
        for layer in self.layer_architecture:
            layer_index = layer['layer'] - 1

            print('layer_index: ', layer_index)

            # If it's the first layer, use the provided input size
            if layer_index == 0:
                input_size = input_size
            else:
                input_size = self.layer_architecture[layer_index - 1]['neuron_count']

            output_size = self.layer_architecture[layer_index]['neuron_count']
            current_size = layer['neuron_count']

            # Instanciar pesos e bias aleatorias para salvar para uso futuro
            self.weights[f"pesos_camada{layer_index + 1}"] = (
                    np.random.randn(current_size, input_size) * np.sqrt(2.0 / input_size)
            )
            self.bias[f"bias_camada{layer_index + 1}"] = np.zeros((output_size, 1))
        # Para ReLU, use:
        #self.weights[f"pesos_camada{layer_index + 1}"] = np.random.randn(output_size, input_size) * np.sqrt(2.0 / input_size)

        print('weights: ', self.weights)
        print('bias: ', self.bias)

    # Função Z
    def Z(self, local_weights, local_bias, local_attributes):
        result = np.dot(local_weights, local_attributes) + local_bias
        return result

    # Usar Z e Função de ativação no neuronio para feedforward (esse nome pode melhorar lol)
    def feedforward(self, attributes):
        # Carrega nova saída de attributos para a próxima layer.
        y = attributes

        cache = {"A0": attributes}

        for l in range(1, len(self.weights) + 1):

            sum = self.Z(self.weights[f"pesos_camada{l}"], self.bias[f"bias_camada{l}"], y)
            y = self.layer_architecture[l - 1]['activation_func'](sum)
            cache[f"Z{l}"] = sum
            cache[f"A{l}"] = y

        return y, cache


    def get_activation_derivative(self, activation_func, Z):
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
            'relu': self.derivative_relu,
            'leaky_relu': self.derivative_leaky_relu,
            'sigmoid': self.derivative_sigmoid,
            'tanh': self.derivative_tanh,
            'elu': self.derivative_elu,
            'swish': self.derivative_swish,
            'identity': self.derivative_linear,
            'softmax': lambda x: np.ones_like(x)  # Tratamento especial para softmax
        }

        if func_name in derivative_map:
            return derivative_map[func_name](Z)
        else:
            raise ValueError(f"Derivada não encontrada para função: {func_name}")

   
    def backpropagation(self, cache, y_true, y_pred, func_derivada_custo):
        """
        Calcula os gradientes usando backpropagation
        Args:
            cache: dicionário com Z e A de cada camada (do feedforward)
            weights: dicionário com pesos de cada camada
            bias: dicionário com bias de cada camada
            layer_architecture: lista com configuração das camadas
            y_true: valor real/esperado
            y_pred: predição da rede
            func_derivada_custo: função derivada do custo
        Returns:
            grads: dicionário com gradientes dW e dbias de cada camada
        """
        grads = {}
        tamanho_camada = len(self.layer_architecture)

        # Garantir que y_true e y_pred sejam matrizes coluna
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)

        # Inicio: ERRO NA CAMADA DE SAÍDA
        # Derivada da função de custo
        dE_dA = func_derivada_custo(y_true, y_pred)

        # Pegar a função de ativação da última camada
        output_activation = self.layer_architecture[tamanho_camada - 1]['activation_func']

        # Derivada da ativação da última camada
        Z_output = cache[f"Z{tamanho_camada}"]
        dA_dZ = self.get_activation_derivative(output_activation, Z_output)

        # Erro na última camada (combinando custo + ativação)
        dE_dZ = dE_dA * dA_dZ

        # 2. BACKPROPAGATION CAMADA POR CAMADA
        for l in reversed(range(1, tamanho_camada + 1)):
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
                peso =self. weights[f"pesos_camada{l}"]
                dE_dA_prev = np.dot(peso.T, dE_dZ)
                # Derivada da ativação da camada anterior
                Z_prev = cache[f"Z{l-1}"]
                activation_prev = self.layer_architecture[l - 2]['activation_func']
                dA_dZ_prev = self.get_activation_derivative(activation_prev, Z_prev)

                # Erro para próxima iteração
                dE_dZ = dE_dA_prev * dA_dZ_prev
        return grads


    def update_parameters(self, grads):
        """
        Atualiza pesos usando gradiente descendente
        """
        length_weight = len(self.weights)

        for l in range(1, length_weight + 1):
            # Atualizar PESOS
           self.weights[f"pesos_camada{l}"] -= self.learning_rate * grads[f"dW{l}"]
            # Atualizar BIAS
           self.bias[f"bias_camada{l}"] -= self.learning_rate * grads[f"db{l}"]

        return self.weights, self.bias


    # Treinamento
    def train(self, X_train, y_train, epochs=1000, verbose=True):
        loss_func = self.cost_functions[self.cost_function]['loss']
        loss_derivative = self.cost_functions[self.cost_function]['derivative']
        history = {'epochs': [], 'loss': []}

        # Garantir formato
        if X_train.ndim == 1:
            X_train = X_train.reshape(-1, 1)
        if y_train.ndim == 1:
            y_train = y_train.reshape(-1, 1)

        for epoch in range(epochs):
            # ===== 1. FORWARD PASS =====
            y_pred, cache = self.feedforward(X_train)

            # ===== 2. CALCULAR ERRO =====
            loss = loss_func(y_train, y_pred)
            history['loss'].append(loss)
            history['epochs'].append(epoch)

            # ===== 3. BACKWARD PASS =====
            grads = self.backpropagation(cache, y_train, y_pred, loss_derivative)            
            # ===== 4. ATUALIZAR PESOS =====
            self.update_parameters(grads)

            history['epochs'].append(epoch)
            history['loss'].append(loss)

            if verbose and epoch % 100 == 0:
                print(f"Época {epoch}/{epochs} - Loss: {loss:.6f}")

        return history
