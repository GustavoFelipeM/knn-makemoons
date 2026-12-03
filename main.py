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
    RUIDO = 0.3     # variancia dos dados: maior = luas mais espalhadas e sobrepostas
    N_FOLDS = 3
    VALORES_K = [1, 3, 7, 15, 31, 61, 121, 201, 251]  # maximo < 283 (tamanho do treino de cada fold)

    # Pipeline de Dados e Modelo
    X, y = gerar_dados(noise=RUIDO, seed=SEED)
    X_tr, X_te, y_tr, y_te = dividir_treino_teste(X, y, seed=SEED)
    df_resultados = avaliar_valores_k(X_tr, y_tr, VALORES_K, n_folds=N_FOLDS, seed=SEED)
    cenarios = identificar_cenarios(df_resultados)
    avaliar_teste(X_tr, y_tr, X_te, y_te, cenarios["k_bom"])

    # Pipeline Visual
    plotar_curva_validacao(df_resultados, n_folds=N_FOLDS, **cenarios)
    plotar_fronteiras_decisao(X_tr, y_tr, **cenarios)

    print("\nArquivos gerados na pasta 'outputs/'.")
    exibir_graficos()

if __name__ == "__main__":
    main()

