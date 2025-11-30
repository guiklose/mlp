import numpy as np


class MLP:
    def __init__(self, layer_architecture=None, input_size=None, learning_rate=0.01, cost_function='mse'):
        """
        Args:
            layer_architecture: Lista de dicionários com configuração das camadas (ou None para modo interativo)
            input_size: Tamanho da entrada (número de features)
            learning_rate: Taxa de aprendizado
            cost_function: 'mse', 'binary_crossentropy' ou 'categorical_crossentropy'
        """
        self.learning_rate = learning_rate
        self.cost_function = cost_function
        self.weights = {}
        self.bias = {}
        
        # Modo interativo: construir rede via terminal
        if layer_architecture is None:
            self.layer_architecture = self.build_network()
            if input_size is None:
                input_size = int(input("Número de features de entrada: "))
        else:
            self.layer_architecture = layer_architecture
        
        if input_size is not None:
            self.start_random_weights(input_size)


    # ==================== FUNÇÕES DE ATIVAÇÃO ====================
    @staticmethod
    def relu(z):
        return np.maximum(0.0, z)

    @staticmethod
    def derivative_relu(x):
        return (x > 0.0).astype(float)

    @staticmethod
    def leaky_relu(z, alpha=0.01):
        return np.where(z > 0, z, alpha * z)

    @staticmethod
    def derivative_leaky_relu(x, alpha=0.01):
        dz = np.ones_like(x)
        dz[x < 0] = alpha
        return dz

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -200, 200)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def derivative_sigmoid(x):
        s = MLP.sigmoid(x)
        return s * (1.0 - s)

    @staticmethod
    def tanh(z):
        return np.tanh(z)

    @staticmethod
    def derivative_tanh(x):
        t = np.tanh(x)
        return 1.0 - t ** 2

    @staticmethod
    def elu(z, alpha=1.0):
        return np.where(z >= 0, z, alpha * (np.exp(z) - 1))

    @staticmethod
    def derivative_elu(x, alpha=1.0):
        return np.where(x >= 0, 1, alpha * np.exp(x))

    @staticmethod
    def swish(z):
        return z * MLP.sigmoid(z)

    @staticmethod
    def derivative_swish(x):
        s = MLP.sigmoid(x)
        return s + x * s * (1 - s)

    @staticmethod
    def identity(z):
        return z

    @staticmethod
    def derivative_linear(x):
        return np.ones_like(x)

    @staticmethod
    def softmax(z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)


    # FUNÇÕES DE CUST
    @staticmethod
    def mean_squared_error(y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    @staticmethod
    def mse_derivative(y_true, y_pred):
        return 2 * (y_pred - y_true) / y_true.size

    @staticmethod
    def binary_crossentropy(y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    @staticmethod
    def binary_crossentropy_derivative(y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -(y_true / y_pred - (1 - y_true) / (1 - y_pred)) / y_true.size

    @staticmethod
    def categorical_crossentropy(y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

    @staticmethod
    def categorical_crossentropy_derivative(y_true, y_pred):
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


    def build_network(self):
        """Constrói a arquitetura da rede de forma interativa"""
        activation_options = {
            "1": {'name': 'relu', 'exec_func': self.relu},
            "2": {'name': 'leaky_relu', 'exec_func': self.leaky_relu},
            "3": {'name': 'sigmoid', 'exec_func': self.sigmoid},
            "4": {'name': 'tanh', 'exec_func': self.tanh},
            "5": {'name': 'elu', 'exec_func': self.elu},
            "6": {'name': 'swish', 'exec_func': self.swish},
            "7": {'name': 'identity', 'exec_func': self.identity},
            "8": {'name': 'softmax', 'exec_func': self.softmax},
        }

        cost_options = {
            "1": "mse",
            "2": "binary_crossentropy",
            "3": "categorical_crossentropy"
        }

        print("\n" + "="*50)
        print("🧠 CONFIGURAÇÃO DA REDE NEURAL")
        print("="*50)
        
        num_layers = int(input("\n📊 Número de camadas: "))
        layer_architecture = []

        print("\n🔹 FUNÇÕES DE ATIVAÇÃO DISPONÍVEIS:")
        for key, info in activation_options.items():
            print(f"  {key}. {info['name']}")

        for i in range(num_layers):
            print(f"\n{'─'*50}")
            print(f"⚙️  CAMADA {i+1}")
            print(f"{'─'*50}")
            
            neuron_count = int(input("  Número de neurônios: "))

            while True:
                choice = input("  Função de ativação (1-8): ").strip()
                if choice in activation_options:
                    activation_func = activation_options[choice]['exec_func']
                    break
                print("  ❌ Escolha inválida! Tente novamente.")

            # Última camada: escolher função de custo
            if i == num_layers - 1:
                print("\n🔹 FUNÇÕES DE CUSTO DISPONÍVEIS:")
                for key, name in cost_options.items():
                    print(f"  {key}. {name}")
                
                while True:
                    cost_choice = input("  Escolha a função de custo (1-3): ").strip()
                    if cost_choice in cost_options:
                        self.cost_function = cost_options[cost_choice]
                        cost_func = self.cost_function
                        break
                    print("  ❌ Escolha inválida! Tente novamente.")
            else:
                cost_func = None

            layer_architecture.append({
                "layer": i + 1,
                "neuron_count": neuron_count,
                "activation_func": activation_func,
                "cost_func": cost_func
            })

        print("\n" + "="*50)
        print("✅ REDE NEURAL CONFIGURADA")
        print("="*50)
        for layer in layer_architecture:
            func_name = layer['activation_func'].__name__
            cost_info = f" | Custo: {layer['cost_func']}" if layer['cost_func'] else ""
            print(f"Camada {layer['layer']}: {layer['neuron_count']} neurônios | Ativação: {func_name}{cost_info}")
        print("="*50 + "\n")

        return layer_architecture


    def start_random_weights(self, input_size):
        """Inicializa pesos com He initialization"""
        for layer in self.layer_architecture:
            layer_index = layer['layer'] - 1

            if layer_index == 0:
                prev_size = input_size
            else:
                prev_size = self.layer_architecture[layer_index - 1]['neuron_count']

            current_size = layer['neuron_count']

            # He initialization (melhor para ReLU)
            self.weights[f"pesos_camada{layer_index + 1}"] = (
                np.random.randn(current_size, prev_size) * np.sqrt(2.0 / prev_size)
            )
            self.bias[f"bias_camada{layer_index + 1}"] = np.zeros((current_size, 1))


    # PROPAGAÇÃO
    def feedforward(self, attributes):
        """Forward propagation"""
        y = attributes
        cache = {"A0": attributes}

        for l in range(1, len(self.weights) + 1):
            z = np.dot(self.weights[f"pesos_camada{l}"], y) + self.bias[f"bias_camada{l}"]
            y = self.layer_architecture[l - 1]['activation_func'](z)
            
            cache[f"Z{l}"] = z
            cache[f"A{l}"] = y

        return y, cache


    def get_activation_derivative(self, activation_func, Z):
        """Retorna a derivada da função de ativação"""
        func_name = activation_func.__name__

        derivative_map = {
            'relu': self.derivative_relu,
            'leaky_relu': self.derivative_leaky_relu,
            'sigmoid': self.derivative_sigmoid,
            'tanh': self.derivative_tanh,
            'elu': self.derivative_elu,
            'swish': self.derivative_swish,
            'identity': self.derivative_linear,
            'softmax': lambda x: np.ones_like(x)
        }

        if func_name in derivative_map:
            return derivative_map[func_name](Z)
        else:
            raise ValueError(f"Derivada não encontrada para: {func_name}")


    def backpropagation(self, cache, y_true, y_pred, func_derivada_custo):
        grads = {}
        tamanho_camada = len(self.layer_architecture)

        # Garantir que y_true e y_pred sejam matrizes coluna
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)

        # TRATAMENTO ESPECIAL DA CAMADA DE SAÍDA
        output_activation = self.layer_architecture[tamanho_camada - 1]['activation_func']
        funcao_custo = self.cost_function

        # Caso 1: REGRESSÃO (identity + mse)
        if output_activation.__name__ == "identity" and funcao_custo == "mse":
            de_dz = (y_pred - y_true)

        # Caso 2: CLASSIFICAÇÃO BINÁRIA (sigmoid + binary_crossentropy)
        elif output_activation.__name__ == "sigmoid" and funcao_custo == "binary_crossentropy":
            de_dz = (y_pred - y_true)

        # Caso 3: CLASSIFICAÇÃO MULTICLASSE (softmax + categorical_crossentropy)
        elif output_activation.__name__ == "softmax" and funcao_custo == "categorical_crossentropy":
            de_dz = (y_pred - y_true)

        # Caso geral (fallback)
        else:
            de_da = func_derivada_custo(y_true, y_pred)
            z_output = cache[f"Z{tamanho_camada}"]
            da_dz = self.get_activation_derivative(output_activation, z_output)
            de_dz = de_da * da_dz

        # BACKPROP PARA AS CAMADAS OCULTAS
        for l in reversed(range(1, tamanho_camada + 1)):

            Activacion_prev = cache[f"A{l-1}"]

            grads[f"dW{l}"] = np.dot(de_dz, Activacion_prev.T)
            grads[f"db{l}"] = np.sum(de_dz, axis=1, keepdims=True)

            if l > 1:
                peso = self.weights[f"pesos_camada{l}"]
                de_da_prev = np.dot(peso.T, de_dz)

                z_prev = cache[f"Z{l-1}"]
                activation_prev = self.layer_architecture[l - 2]['activation_func']
                da_dz_prev = self.get_activation_derivative(activation_prev, z_prev)

                de_dz = de_da_prev * da_dz_prev

        return grads


    def update_parameters(self, grads, clip_value=5.0):
        """Atualiza pesos e bias com gradient clipping"""
        for l in range(1, len(self.weights) + 1):
            # Gradient clipping
            grads[f"dW{l}"] = np.clip(grads[f"dW{l}"], -clip_value, clip_value)
            grads[f"db{l}"] = np.clip(grads[f"db{l}"], -clip_value, clip_value)
            
            # Atualizar parâmetros
            self.weights[f"pesos_camada{l}"] -= self.learning_rate * grads[f"dW{l}"]
            self.bias[f"bias_camada{l}"] -= self.learning_rate * grads[f"db{l}"]

        return self.weights, self.bias


    # ==================== TREINAMENTO ====================
    def train(self, X_train, y_train, epochs=1000, verbose=True):
        """Treina a rede neural"""
        loss_func = self.cost_functions[self.cost_function]['loss']
        loss_derivative = self.cost_functions[self.cost_function]['derivative']
        history = {'epochs': [], 'loss': []}

        # Garantir formato
        if X_train.ndim == 1:
            X_train = X_train.reshape(-1, 1)
        if y_train.ndim == 1:
            y_train = y_train.reshape(-1, 1)

        for epoch in range(epochs):
            # Forward
            y_pred, cache = self.feedforward(X_train)

            # Loss
            loss = loss_func(y_train, y_pred)
            
            # Backward
            grads = self.backpropagation(cache, y_train, y_pred, loss_derivative)
            
            # Update
            self.update_parameters(grads)

            history['epochs'].append(epoch)
            history['loss'].append(loss)

            if verbose and epoch % 100 == 0:
                print(f"Época {epoch}/{epochs} - Loss: {loss:.6f}")

        return history
