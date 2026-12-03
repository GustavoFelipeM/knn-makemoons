import matplotlib.pyplot as plt
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.neighbors import KNeighborsClassifier

def plotar_curva_validacao(df, k_over, k_bom, k_under, n_folds=3, arquivo_saida="outputs/curva_knn.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["k"], df["f1_treino"], "o-", label="F1 treino")
    ax.plot(df["k"], df["f1_val"], "s-", label=f"F1 validação ({n_folds}-fold)")
    ax.fill_between(
        df["k"],
        df["f1_val"] - df["f1_val_std"],
        df["f1_val"] + df["f1_val_std"],
        alpha=0.2,
    )
    
    cenarios = [
        (k_over, "overfitting", "tab:red", "left"),
        (k_bom, "boa generalização", "tab:green", "left"),
        (k_under, "underfitting", "tab:orange", "right"),
    ]
    
    for k, nome, cor, lado in cenarios:
        ax.axvline(k, color=cor, ls="--", alpha=0.7)
        ax.text(
            k, 0.03, f" {nome}\n K={k} ", color=cor, fontsize=9,
            va="bottom", ha=lado, transform=ax.get_xaxis_transform()
        )
        
    ax.set_xscale("log")
    ax.set_xlabel("K (número de vizinhos), escala log")
    ax.set_ylabel("F1-Score")
    ax.set_title("KNN + Make Moons: efeito do K")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(arquivo_saida, dpi=150)

def plotar_fronteiras_decisao(X, y, k_over, k_bom, k_under, arquivo_saida="outputs/fronteiras_knn.png"):
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.6))
    cenarios = [
        (k_over, "Overfitting"),
        (k_bom, "Boa generalização"),
        (k_under, "Underfitting"),
    ]
    
    for ax, (k, nome) in zip(eixos, cenarios):
        knn = KNeighborsClassifier(n_neighbors=k).fit(X, y)
        DecisionBoundaryDisplay.from_estimator(
            knn, X, ax=ax, alpha=0.35, cmap="coolwarm", response_method="predict"
        )
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=18)
        ax.set_title(f"{nome} (K={k})")
        ax.set_xticks([])
        ax.set_yticks([])
        
    fig.suptitle("Fronteira de decisão do KNN para cada cenário")
    fig.tight_layout()
    fig.savefig(arquivo_saida, dpi=150)

def exibir_graficos():
    plt.show()