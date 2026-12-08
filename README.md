# Banco Elas | Análise e Detecção de Fraudes

Projeto de análise de dados e machine learning aplicado à identificação de transações bancárias suspeitas. A análise combina qualidade de dados, exploração de padrões de comportamento e modelagem preditiva para apoiar decisões de prevenção a fraudes.

## 1. Pergunta de negócio

Como identificar, antes da conclusão da operação, transações com maior probabilidade de fraude sem gerar um volume excessivo de bloqueios indevidos?

O problema é de classificação binária. A variável `suspeita` indica o resultado conhecido da transação:

- `1`: fraude;
- `0`: transação normal.

Como as fraudes representam uma parcela pequena da base, a acurácia isolada não é suficiente para avaliar a solução. Por isso, a análise prioriza precisão, recall e F1-score.

## Equipe

Projeto desenvolvido por:

- Belinessa;
- Camila Lopes;
- Edlaine;
- Júnia;
- Vitoria Moraes;
- Taomara.

## 2. Resumo executivo

- A base possui 1.298 transações e 52 fraudes, uma taxa de 4,06%.
- Foram removidos 18 registros inconsistentes, sem eliminar nenhuma fraude.
- O principal padrão identificado foi a concentração de fraudes na madrugada: 17,2% entre 0h e 5h, contra 3,1% no restante do dia.
- A Random Forest apresentou o melhor F1-score médio na validação cruzada: 0,813.
- No cenário analisado, a Random Forest alcançou precisão média de 1,000 e recall médio de 0,693.
- O limiar de decisão de 0,3 foi adotado como referência operacional, pois aumenta o recall para 0,712, com precisão de 0,925 nas previsões out-of-fold.

## 3. Perfil e qualidade dos dados

Cada registro representa uma movimentação bancária simulada entre maio e outubro de 2026. A base contém informações sobre cliente, conta, horário, modalidade, valor e frequência de operações.

Durante a etapa de qualidade, foram identificados e tratados:

- 6 registros duplicados;
- 25 modalidades Pix com grafias diferentes;
- 6 valores ausentes e 7 categorias ausentes;
- 3 idades de clientes fora do intervalo considerado válido;
- 3 valores negativos;
- campos de conta de destino ausentes em saques e depósitos, considerados ausências esperadas.

Após os tratamentos, a base passou de 1.298 para 1.280 registros. As 52 fraudes originais foram preservadas.

## 4. Principais insights exploratórios

### Concentração por horário

A variável `hora` foi extraída de `data_hora`. As transações realizadas entre 0h e 5h apresentaram taxa de fraude de 17,2%, enquanto o restante do dia apresentou 3,1%.

Esse resultado indica que o horário é uma variável relevante para priorização de alertas. Entretanto, as taxas por hora devem ser interpretadas junto com o volume de transações, pois alguns horários possuem poucas observações.

### Perfil das operações

As fraudes estão concentradas em transferências e, especialmente, em operações via Pix. Esse padrão é coerente com a hipótese de que o golpe explora operações rápidas e difíceis de reverter.

Os resultados exploratórios são utilizados como evidência para a modelagem, mas não devem ser interpretados como relação causal.

## 5. Visualizações principais

### Taxa de fraude por horário

O gráfico evidencia a concentração de fraudes na madrugada e também apresenta o volume de transações por hora, evitando interpretar taxas isoladas sem considerar o tamanho do grupo.

![Taxa de fraude por horário](images/taxa_fraude_hora.png)

### Comparação dos modelos

A Random Forest apresenta o melhor equilíbrio geral entre precisão, recall e F1-score na validação cruzada.

![Comparação dos modelos](images/comparacao_modelos.png)

### Impacto do limiar de decisão

A redução do limiar aumenta a quantidade de fraudes identificadas, mas também eleva o número de falsos alarmes. Essa relação deve ser calibrada conforme o custo de cada tipo de erro.

![Impacto dos limiares](images/impacto_limiares.png)

## 6. Estratégia analítica

### Tratamento

A função `limpar(df)` centraliza as regras de preparação:

- remove duplicidades;
- padroniza `modalidade`;
- remove transações sem `valor`;
- preenche categorias ausentes com `nao_informada`;
- mantém idades de cliente entre 18 e 100 anos;
- remove valores negativos;
- representa a ausência de idade da conta destino com `-1`.

Saques e depósitos sem `conta_destino` são preservados, pois não possuem conta receptora por definição do negócio.

### Modelagem

Foram avaliados:

- `DummyClassifier`, como baseline;
- `DecisionTreeClassifier(max_depth=4)`;
- `RandomForestClassifier`;
- regressão logística com padronização;
- Random Forest com balanceamento de classes, no bloco de análises adicionais.

As variáveis categóricas foram convertidas com `pd.get_dummies`. A avaliação inicial utiliza divisão estratificada em treino e teste, com 70% e 30%, respectivamente.

### Validação

Para reduzir o efeito de uma única divisão — especialmente importante porque há somente 52 fraudes — os modelos principais também foram avaliados com validação cruzada estratificada em cinco partes.

| Modelo | Precisão média | Recall médio | F1-score médio |
| --- | ---: | ---: | ---: |
| Árvore com `hora` | 0,788 | 0,713 | 0,742 |
| Random Forest com `hora` | 1,000 | 0,693 | 0,813 |
| Árvore sem `hora` | 0,955 | 0,691 | 0,797 |
| Random Forest sem `hora` | 1,000 | 0,693 | 0,813 |

A Random Forest foi escolhida pelo melhor F1-score e pela alta precisão. A árvore apresentou recall ligeiramente maior, mas com F1-score inferior.

## 7. Limiar de decisão

O modelo calcula uma probabilidade de fraude. O limiar define a partir de qual probabilidade a transação será classificada como suspeita.

Na avaliação out-of-fold da Random Forest:

| Limiar | Fraudes identificadas | Fraudes não identificadas | Falsos alarmes | Precisão | Recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0,5 | 36 | 16 | 0 | 1,000 | 0,692 |
| 0,3 | 37 | 15 | 3 | 0,925 | 0,712 |
| 0,1 | 45 | 7 | 54 | 0,455 | 0,865 |

O limiar de 0,3 foi adotado como referência equilibrada, por melhorar a detecção de fraudes com um aumento limitado de falsos alarmes. Essa não é uma decisão definitiva: em uma operação real, o parâmetro deve ser recalibrado com base no custo financeiro de cada tipo de erro.

## 8. Artefatos e reprodução

```text
.
├── projeto.ipynb
├── transacoes_equipe_07.csv
├── README.md
├── requirements.txt
├── images/
│   ├── taxa_fraude_hora.png
│   ├── comparacao_modelos.png
│   └── impacto_limiares.png
└── ml/
    ├── projeto.ipynb
    ├── transacoes_equipe_07.csv
    ├── modelo_fraude.joblib
    ├── colunas.joblib
    └── predict.py
```

| Arquivo | Descrição |
| --- | --- |
| `projeto.ipynb` | Notebook completo da análise e modelagem |
| `transacoes_equipe_07.csv` | Base de transações utilizada |
| `ml/modelo_fraude.joblib` | Random Forest treinada com os dados limpos |
| `ml/colunas.joblib` | Colunas e ordem utilizadas no treinamento |
| `ml/predict.py` | Função reutilizável para previsão fora do notebook |

## 9. Como executar

```bash
pip install -r requirements.txt
jupyter notebook
```

Abra `projeto.ipynb` e execute as células em ordem. O notebook reproduz a limpeza, os gráficos, as avaliações e a geração dos artefatos de implantação.

## 10. Função de previsão

O notebook e o módulo `ml/predict.py` disponibilizam `prever(transacao: dict, limiar: float = 0.3)`. A função valida os campos, repete o tratamento dos dados, cria `hora`, alinha as colunas ao treinamento e retorna a classificação e a probabilidade estimada.

Exemplo de retorno:

```python
{
    "suspeita": True,
    "classificacao": "suspeita",
    "probabilidade": 0.38,
    "limiar": 0.3
}
```

## 11. Limitações e próximos passos

Este estudo utiliza uma base simulada e relativamente pequena, com apenas 52 fraudes. Portanto, as métricas podem variar com novas amostras e não devem ser generalizadas diretamente para produção.

O notebook também inclui validação temporal, análise de estabilidade entre os folds e uma análise ilustrativa de custos para os limiares de decisão. Em uma aplicação real, os custos devem ser substituídos pelos valores reais do negócio e o modelo deve ser monitorado continuamente.
