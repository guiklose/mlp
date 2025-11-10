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
