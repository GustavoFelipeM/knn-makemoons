# KNN + Make Moons: efeito do K (overfitting x underfitting)

**Integrantes:** Gustavo Felipe, Lucas Carvalho, Cauan Azevedo

**Disciplina:** Inteligência Artificial, UFRPE (Prof. Pablo A. Sampaio)

## Objetivo

Mostrar, com o modelo **KNN**, como o hiperparâmetro **K** controla o equilíbrio entre
**overfitting**, **boa generalização** e **underfitting**. O K é variado, avaliado com
**validação cruzada** e comparado pelo **F1-Score**.

## Como o projeto funciona

1. **Dados:** `make_moons` gera 500 pontos em 2D, duas classes balanceadas (250/250), não
   linearmente separáveis, com ruído (`noise=0.3`).
2. **Divisão:** 15% dos dados ficam reservados como **teste** (estratificado). O teste só é
   usado no final.
3. **Validação cruzada:** nos 85% restantes, cada K é avaliado com **StratifiedKFold (5 folds)**.
   São medidos F1, precisão e recall, no treino e na validação.
4. **Cenários:** o código identifica automaticamente três valores de K:
   - **Boa generalização:** maior F1 de validação.
   - **Overfitting:** maior *gap* (F1 treino − F1 validação).
   - **Underfitting:** menor F1 de validação entre os K maiores que o K bom.
5. **Teste final:** o K bom é treinado com todo o treino e avaliado uma única vez no teste.
6. **Gráficos:** curva do F1 versus K e fronteiras de decisão dos três cenários.

## Estrutura

```
main.py              orquestra o pipeline
requirements.txt     dependências
src/
  __init__.py        expõe as funções para o main
  modelo.py          dados, divisão, validação cruzada, cenários e teste final
  grafico.py         curva de validação e fronteiras de decisão
outputs/             arquivos gerados (CSV e imagens)
```

### Funções

| Arquivo | Função | O que faz |
|---|---|---|
| `modelo.py` | `gerar_dados` | Gera o dataset `make_moons` |
| `modelo.py` | `dividir_treino_teste` | Separa treino+validação (85%) e teste (15%), estratificado |
| `modelo.py` | `avaliar_valores_k` | Validação cruzada para cada K; salva o CSV de resultados |
| `modelo.py` | `identificar_cenarios` | Escolhe K de overfitting, bom e underfitting |
| `modelo.py` | `avaliar_teste` | Mede F1, precisão e recall do K bom no teste |
| `grafico.py` | `plotar_curva_validacao` | Curva F1 (treino e validação) versus K, escala log |
| `grafico.py` | `plotar_fronteiras_decisao` | Fronteira de decisão do KNN para cada cenário |
| `grafico.py` | `exibir_graficos` | Mostra as figuras na tela |

## Como executar

```bash
pip install -r requirements.txt
python main.py
```

Gera em `outputs/`: `resultados_knn_moons.csv`, `curva_knn.png` e `fronteiras_knn.png`.

## Resultados (seed = 42)

| Cenário | K | F1 treino | F1 validação |
|---|---|---|---|
| Overfitting | 1 | 1,000 | 0,858 |
| Boa generalização | 61 | 0,912 | 0,917 |
| Underfitting | 301 | 0,753 | 0,752 |

**Teste final (K=61): F1 = 0,930** (precisão 0,971, recall 0,892).

### Interpretação

- **K=1:** o vizinho mais próximo de um ponto do treino é ele mesmo, então o F1 de treino é 1,0.
  A fronteira decora o ruído e o desempenho cai na validação (maior gap).
- **K=301:** quase todos os pontos do treino votam em toda previsão. O modelo é simples demais:
  treino e validação são ruins e iguais (gap ≈ 0).
- **K=61:** suaviza o ruído sem perder a forma das luas. Os F1 de validação entre K=7 e K=61
  são praticamente iguais (dentro do desvio padrão), ou seja, há um platô de bons valores.

## Decisões e limitações

- **F1-Score** como métrica principal, por equilibrar precisão e recall. Os dados são balanceados.
- **Sem normalização:** os dois atributos têm escala parecida. Em outros dados seria necessário
  normalizar, pois o KNN é sensível à escala.
- **K máximo = 301:** o treino de cada fold tem 340 pontos, e o KNN exige K menor que isso.
- **Lista de K espaçada:** o K ótimo real pode estar entre os valores testados.
- **Fronteiras:** desenhadas com um KNN treinado em todo o treino+validação, apenas para
  visualização. Quem avalia o desempenho é a validação cruzada.
- O bloco comentado em `main.py` permite testar K aleatórios (opcional).