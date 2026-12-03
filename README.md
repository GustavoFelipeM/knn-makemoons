# KNN + Make Moons: efeito do K (overfitting x underfitting)

**Integrantes:** Gustavo Felipe, Lucas Carvalho, Cauan Azevedo

**Disciplina:** Inteligência Artificial, UFRPE (Prof. Pablo A. Sampaio)

## Objetivo

Mostrar, com o modelo **KNN**, como o hiperparâmetro **K** controla o equilíbrio entre
**overfitting**, **boa generalização** e **underfitting**. O K é variado, avaliado com
**validação cruzada** e comparado pelo **F1-Score**.

## Como o projeto funciona

1. **Dados:** `make_moons` gera 500 pontos em 2D, duas classes balanceadas (250/250), não
   linearmente separáveis, com ruído configurável (`RUIDO = 0.3` no `main.py`). O ruído controla
   a variância dos dados: quanto maior, mais espalhadas e sobrepostas ficam as luas.
2. **Divisão:** 15% dos dados ficam reservados como **teste** (estratificado). O teste só é
   usado no final.
3. **Validação cruzada:** nos 85% restantes, cada K é avaliado com **StratifiedKFold (3 folds)**.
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
| Overfitting | 1 | 1,000 | 0,864 |
| Boa generalização | 31 | 0,921 | 0,929 |
| Underfitting | 251 | 0,746 | 0,752 |

**Teste final (K=31): F1 = 0,944** (precisão 0,971, recall 0,919).

### Efeito do ruído (variância dos dados)

Alterando `RUIDO` no `main.py` (3 folds, mesma seed):

| Ruído | K bom | F1 validação do K bom | Gap do K=1 |
|---|---|---|---|
| 0,1 | 1 | 1,000 | 0,000 |
| 0,3 | 31 | 0,928 | 0,136 |
| 0,5 | 31 | 0,826 | 0,235 |

Com pouco ruído as classes quase não se sobrepõem e o K=1 já é perfeito (não há overfitting
a mostrar). Com mais ruído, o K=1 passa a decorar pontos fora do lugar e o gap aumenta.

### Interpretação

- **K=1:** o vizinho mais próximo de um ponto do treino é ele mesmo, então o F1 de treino é 1,0.
  A fronteira decora o ruído e o desempenho cai na validação (maior gap).
- **K=251:** quase todos os pontos do treino votam em toda previsão. O modelo é simples demais:
  treino e validação são ruins e iguais (gap ≈ 0).
- **K=31:** suaviza o ruído sem perder a forma das luas. Os F1 de validação entre K=7 e K=61
  são próximos (dentro do desvio padrão, ~0,03), ou seja, há um platô de bons valores.

## Decisões e limitações

- **F1-Score** como métrica principal, por equilibrar precisão e recall. Os dados são balanceados.
- **Sem normalização:** os dois atributos têm escala parecida. Em outros dados seria necessário
  normalizar, pois o KNN é sensível à escala.
- **3 folds:** menos repetições, mas cada fold treina com ~283 pontos (2/3 de 425).
- **K máximo = 251:** o KNN exige K menor que o tamanho do treino de cada fold (~283).
- **Lista de K espaçada:** o K ótimo real pode estar entre os valores testados.
- **Fronteiras:** desenhadas com um KNN treinado em todo o treino+validação, apenas para
  visualização. Quem avalia o desempenho é a validação cruzada.