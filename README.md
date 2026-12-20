# Detecção de Fraude em Cartão de Crédito

Projeto de classificação em transações reais de cartão de crédito, com foco em avaliar corretamente um problema **desbalanceado**: quando a fraude é rara, a acurácia engana.

- **Notebook:** [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb) (Google Colab, com as saídas salvas)
- **Base de dados:** https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
  O notebook lê a base direto pelo link. O arquivo não está no repositório porque passa do limite de 100 MB do GitHub.

## 1. O problema e por que o desbalanceamento muda a avaliação

A base tem **284.807 transações** e 31 colunas: `Time` (momento), `Amount` (valor), `Class` (1 = fraude, 0 = normal) e `V1` a `V28` (variáveis transformadas por PCA para proteger a privacidade). Não há valores nulos.

Só **492 transações (0,17%)** são fraude. Um modelo que responde "não é fraude" para tudo teria **99,83% de acurácia** e **recall de fraude igual a 0**: acerta quase sempre e não serve para nada. Por isso a avaliação olha a classe de fraude:

- **Recall:** quantas fraudes reais o modelo encontrou.
- **Precisão:** quantas das transações marcadas como fraude eram mesmo fraude.
- **F1:** equilíbrio entre as duas.

Também usei a curva de **precisão x recall** e o **PR AUC**, mais informativos que a ROC em dados desbalanceados.

## 2. Preparação dos dados

- `Amount` tem cauda muito longa (média 88,35, mediana 22,00, máximo 25.691,16), então apliquei `np.log1p`, criando `Amount_log`.
- Divisão 80/20 com `stratify`, mantendo a proporção de fraudes: **394 fraudes no treino e 98 no teste** (0,173% e 0,172%).
- `StandardScaler` em `Time` e `Amount_log`, dentro de um `Pipeline`, para ser ajustado só com o treino e não vazar informação do teste (*data leakage*). `V1` a `V28` já vêm de PCA e não foram reescaladas.
- Peso maior para a fraude: `class_weight='balanced'` (Regressão Logística e Random Forest) e `scale_pos_weight` ≈ 577,3 (XGBoost).

## 3. Comparação dos modelos

Classe de fraude, conjunto de teste (98 fraudes), limiar 0,5:

| Modelo | Precisão | Recall | F1 | PR AUC | ROC AUC |
|---|---|---|---|---|---|
| Regressão Logística (baseline) | 0,0602 | **0,9184** | 0,1129 | 0,7113 | 0,9712 |
| Random Forest | **0,9487** | 0,7551 | **0,8409** | **0,8650** | 0,9530 |
| XGBoost | 0,6260 | 0,8367 | 0,7162 | 0,8534 | **0,9862** |

Matrizes de confusão (`[[verdadeiro normal, falso alarme], [fraude perdida, fraude detectada]]`):

| Modelo | Fraudes detectadas | Fraudes perdidas | Falsos alarmes |
|---|---|---|---|
| Regressão Logística | 90 | 8 | 1.406 |
| Random Forest | 74 | 24 | 4 |
| XGBoost | 82 | 16 | 49 |

**Análise.** A Regressão Logística tem o maior recall (encontrou 90 das 98 fraudes), mas a precisão é de apenas 6%: gerou 1.406 falsos alarmes, o que a tornaria inviável na prática. O Random Forest foi o oposto: quase não erra quando marca fraude (apenas 4 falsos alarmes), mas deixou passar 24 fraudes. O XGBoost ficou no meio-termo, com o melhor equilíbrio entre os dois lados entre os modelos de recall alto. Pelo F1 e pelo PR AUC, o Random Forest foi o melhor; pelo recall, a Regressão Logística.

A curva ROC deixa os três modelos parecerem muito parecidos (AUC entre 0,95 e 0,99), porque os verdadeiros negativos são enormes. A curva de precisão x recall mostra a diferença real: a Regressão Logística (AP = 0,71) fica bem abaixo dos modelos de árvores (0,85 e 0,87).

Com só 98 fraudes no teste, cada fraude a mais ou a menos muda o recall em cerca de 1 ponto percentual, então as diferenças pequenas entre modelos devem ser lidas com cautela.

## 4. Ajuste, limiar de decisão e SHAP

### Ajuste de hiperparâmetros

XGBoost em um `Pipeline` (padronização + modelo) com `GridSearchCV`, 3 partes de validação cruzada estratificada, escolhendo pelo **recall**. Melhores parâmetros: `max_depth=3`, `n_estimators=100`, `learning_rate=0.1` (recall médio na validação cruzada: 0,8579).

Ponto de atenção: otimizar só o recall empurra o modelo a marcar fraude com mais facilidade. Com limiar 0,5, o modelo ajustado subiu o recall de 0,8367 para 0,8980, mas a precisão caiu de 0,6260 para 0,1811 (e o F1 de 0,7162 para 0,3014). Ganhou fraudes detectadas (88 contra 82) ao custo de 398 falsos alarmes (contra 49).

### Limiar de decisão

Varredura de limiares no modelo ajustado:

| Limiar | Precisão | Recall | F1 |
|---|---|---|---|
| 0,1 | 0,0229 | 0,9286 | 0,0448 |
| 0,2 | 0,0487 | 0,9184 | 0,0925 |
| 0,3 | 0,0804 | 0,9082 | 0,1477 |
| 0,4 | 0,1221 | 0,8980 | 0,2149 |
| 0,5 | 0,1811 | 0,8980 | 0,3014 |
| 0,7 | 0,3175 | 0,8878 | 0,4677 |
| 0,9 | 0,5570 | 0,8469 | 0,6721 |

Testei o limiar 0,3, sugerido no desafio. Comparado com 0,5, ele detecta apenas **1 fraude a mais (89 contra 88)** e gera **1.018 falsos alarmes contra 398**. Ou seja, o ganho de recall é mínimo e o custo é grande. Por isso **escolhi 0,7**: mantém 87 das 98 fraudes (recall 0,8878) e reduz bastante os falsos alarmes (precisão de 0,3175, cerca de 187 falsos alarmes), um equilíbrio melhor entre recall e precisão. Se o custo de deixar passar uma fraude for muito maior que o de investigar um alerta falso, um limiar menor poderia ser preferível; essa escolha depende do negócio.

### O que o SHAP mostrou

- **Variáveis mais importantes** (média do valor absoluto do SHAP): `V14` (1,39), `V4` (1,19), `V10` (0,60), `V12` (0,37) e `V26` (0,28). `Amount_log` aparece com peso pequeno (0,17).
- **Direção do efeito** (gráfico beeswarm): valores **baixos** de `V14`, `V10` e `V12` aumentam a chance de fraude, e valores **altos** de `V4` também.
- **Uma fraude individual** (gráfico waterfall): o modelo atribuiu um score alto (f(x) = 7,14, em log-odds, contra uma base de -0,017). Os maiores empurrões vieram de `V14` (+2,59), `V10` (+1,06), `V17` (+0,94), `V7` (+0,64) e `V16` (+0,60).
- Como `V1` a `V28` são componentes de PCA, não dá para dizer o que cada uma representa no mundo real. O SHAP mostra **quais** componentes pesaram, não o significado delas.

## 5. O que mudei em relação ao que a Expert fez

- Coloquei o `StandardScaler` dentro do `Pipeline` em **todos** os modelos, e não só no final, para evitar vazamento de dados desde o baseline.
- No XGBoost, usei `scale_pos_weight` calculado a partir da proporção real de fraudes do treino (≈ 577,3).
- Em vez de apenas trocar 0,5 por 0,3, fiz uma **varredura de limiares** (0,1 a 0,9) e comparei as matrizes de confusão. Isso mostrou que 0,3 não compensava, e escolhi 0,7.
- Usei o **PR AUC** como métrica principal ao lado de recall, precisão e F1.
- Rodei o SHAP de forma global (barras e beeswarm) e também em uma fraude individual.
- Registrei que o `GridSearchCV` otimizado só por recall reduziu muito a precisão e o F1 em comparação ao XGBoost sem ajuste.

## Como rodar

1. Abra o notebook no Google Colab.
2. Use **Ambiente de execução > Executar tudo**. O Random Forest e o `GridSearchCV` podem levar alguns minutos.
3. A primeira célula instala o `shap`.

## Tecnologias

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib.
