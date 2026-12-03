import warnings
import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

def gerar_dados(n_samples=500, noise=0.3, seed=42):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    print(f"X: {X.shape} | classes: {np.unique(y)}")
    return X, y

def dividir_treino_teste(X, y, tamanho_teste=0.15, seed=42):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=tamanho_teste, stratify=y, random_state=seed
    )
    print(f"Treino+validacao: {len(X_tr)} | Teste: {len(X_te)}")
    return X_tr, X_te, y_tr, y_te

def avaliar_valores_k(X, y, valores_k, n_folds=3, seed=42, caminho_csv="outputs/resultados_knn_moons.csv"):
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scoring = {"f1": "f1", "precision": "precision", "recall": "recall"}

    linhas = []
    for k in valores_k:
        modelo = KNeighborsClassifier(n_neighbors=k)
        res = cross_validate(
            modelo, X, y, cv=cv, scoring=scoring, return_train_score=True, n_jobs=-1
        )
        linhas.append({
            "k": k,
            "f1_treino": res["train_f1"].mean(),
            "f1_val": res["test_f1"].mean(),
            "f1_val_std": res["test_f1"].std(),
            "precisao_val": res["test_precision"].mean(),
            "recall_val": res["test_recall"].mean(),
        })
        print(f"K={k:3d} | F1 treino={linhas[-1]['f1_treino']:.4f} | F1 val={linhas[-1]['f1_val']:.4f}")

    df = pd.DataFrame(linhas)
    df["gap"] = df["f1_treino"] - df["f1_val"]
    df.to_csv(caminho_csv, index=False)
    print("\n", df.round(4).to_string(index=False))
    return df

def identificar_cenarios(df):
    bom = df.loc[df["f1_val"].idxmax()]
    over = df.loc[df["gap"].idxmax()]
    under = df[df["k"] > bom["k"]].loc[lambda d: d["f1_val"].idxmin()]

    cenarios = {
        "k_bom": int(bom["k"]),
        "k_over": int(over["k"]),
        "k_under": int(under["k"]),
    }

    print(f"\nBoa generalização: K={cenarios['k_bom']}  (F1 val = {bom['f1_val']:.3f})")
    print(f"Overfitting:       K={cenarios['k_over']}  (F1 treino = {over['f1_treino']:.3f}, F1 val = {over['f1_val']:.3f})")
    print(f"Underfitting:      K={cenarios['k_under']}  (F1 treino = {under['f1_treino']:.3f}, F1 val = {under['f1_val']:.3f})")
    
    return cenarios

def avaliar_teste(X_tr, y_tr, X_te, y_te, k):
    modelo = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
    pred = modelo.predict(X_te)
    f1 = f1_score(y_te, pred)
    print(f"\nTESTE FINAL (K={k}): F1={f1:.3f} | "
          f"precisao={precision_score(y_te, pred):.3f} | recall={recall_score(y_te, pred):.3f}")
    return f1
