import os
from src import (
    gerar_dados,
    dividir_treino_teste,
    avaliar_teste,
    avaliar_valores_k,
    identificar_cenarios,
    plotar_curva_validacao,
    plotar_fronteiras_decisao,
    exibir_graficos,
)

def main():
    os.makedirs("outputs", exist_ok=True)

    SEED = 42
    VALORES_K = [1, 3, 7, 15, 31, 61, 121, 201, 301]  # maximo < 340 (tamanho do treino de cada fold)

    # TESTE (descomente para usar K aleatório; comente a linha de cima)
    # import random
    # VALORES_K = set()
    # while len(VALORES_K) < 10:
    #     VALORES_K.add(int(10 ** random.uniform(0, 2.6)))   # de 1 até ~398
    # VALORES_K = sorted(VALORES_K)

    # Pipeline de Dados e Modelo
    X, y = gerar_dados(seed=SEED)
    X_tr, X_te, y_tr, y_te = dividir_treino_teste(X, y, seed=SEED)
    df_resultados = avaliar_valores_k(X_tr, y_tr, VALORES_K, seed=SEED)
    cenarios = identificar_cenarios(df_resultados)
    avaliar_teste(X_tr, y_tr, X_te, y_te, cenarios["k_bom"])

    # Pipeline Visual
    plotar_curva_validacao(df_resultados, **cenarios)
    plotar_fronteiras_decisao(X_tr, y_tr, **cenarios)

    print("\nArquivos gerados na pasta 'outputs/'.")
    exibir_graficos()

if __name__ == "__main__":
    main()

