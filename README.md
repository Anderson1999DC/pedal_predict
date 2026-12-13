# Previsão de demanda de aluguel de bicicletas

### EDA · Séries temporais · Prophet · Sazonalidade · FastAPI · Docker · Deploy

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Prophet](https://img.shields.io/badge/Prophet-0072B2?style=for-the-badge)](https://facebook.github.io/prophet/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-deployed-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Status](https://img.shields.io/badge/API-online-28a745?style=for-the-badge)](https://pedal-predict.onrender.com/)

> Análise exploratória e modelo de série temporal para estimar quantos aluguéis de bicicleta acontecem por dia em Londres,
> com escolha do modelo por RMSE em um período de teste separado no tempo

**[Acessar interface interativa](https://pedal-predict.onrender.com/)** | **[Documentação da API](https://pedal-predict.onrender.com/docs)**

---

## Índice

- [Contexto](#contexto)
- [Objetivos](#objetivos)
- [Perguntas de negócio](#perguntas-de-negócio)
- [Pipeline do projeto](#pipeline-do-projeto)
- [Tecnologias utilizadas](#tecnologias-utilizadas)
- [Dataset](#dataset)
- [Análise exploratória](#análise-exploratória)
- [Modelagem](#modelagem)
- [Resultados e limitações](#resultados-e-limitações)
- [API em produção](#api-em-produção)
- [Como executar](#como-executar)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Autor](#autor)

---

## Contexto

O estudo parte do cenário de uma empresa de aluguel de bicicletas por aplicativo, a Cooltra, com uma unidade em Londres. A demanda muda com o horário, o dia da semana, feriados, clima e estação do ano. Sem uma estimativa, a empresa corre dois riscos: faltar bicicleta nos picos, o que custa receita e clientes, ou deixar bicicletas paradas nos vales, o que custa dinheiro sem retorno.

Usei dois anos de dados e horários para entender o que move os aluguéis e para prever o total diário com o Prophet. O modelo final foi publicado como API com interface web.

| Etapa | Descrição |
| --- | --- |
| Limpeza | 15 linhas duplicadas removidas e 23 valores ausentes de temperatura interpolados |
| EDA | Variáveis numéricas, categóricas, horário, mês e estação contra o total de aluguéis |
| Série diária | Soma dos aluguéis por dia, 730 dias |
| Modelagem | Prophet com divisão temporal: 584 dias de treino e 146 de teste |
| Validação | RMSE no período de teste, comparando três versões do modelo |
| Deploy | API REST com FastAPI, Docker e Render |

---

## Objetivos

- Entender quais fatores se associam ao número de aluguéis
- Prever o total diário de aluguéis em datas futuras
- Comparar o Prophet padrão, o Prophet com sazonalidade anual e o Prophet treinado sem outliers
- Publicar o modelo como uma API REST com uma interface simples

---

## Perguntas de negócio

| # | Hipótese |
| --- | --- |
| 1 | Temperatura, umidade e vento influenciam a demanda? |
| 2 | Feriados e fins de semana mudam o número de aluguéis? |
| 3 | O clima (chuva, neve, céu limpo) e a estação do ano importam? |
| 4 | Como a demanda varia ao longo do dia, em dias úteis e no fim de semana? |
| 5 | Existe um padrão semanal e anual que permita prever os próximos meses? |
| 6 | Remover os dias atípicos do treino melhora a previsão? |

---

## Pipeline do projeto

```mermaid
flowchart TD
    A(["Dataset<br/>17.429 registros horários"]) --> B["Limpeza<br/>duplicatas e nulos"]
    B --> C["EDA"]
    C --> D["Soma diária<br/>730 dias"]
    D --> E["Divisão temporal<br/>584 treino · 146 teste"]
    E --> F["Prophet padrão"]
    F --> G["Sazonalidade anual"]
    G --> H["Remoção de outliers<br/>detectados só no treino"]
    H --> I["Modelo final<br/>todos os dias, sem outliers"]
    I --> J["API REST<br/>FastAPI · Docker"]
    J --> K(["Deploy<br/>Render · Link público"])

    style A fill:#4A90D9,color:#fff,stroke:none
    style K fill:#28a745,color:#fff,stroke:none
    style B fill:#6C757D,color:#fff,stroke:none
    style C fill:#6C757D,color:#fff,stroke:none
    style D fill:#6C757D,color:#fff,stroke:none
    style E fill:#6C757D,color:#fff,stroke:none
    style F fill:#6C757D,color:#fff,stroke:none
    style G fill:#6C757D,color:#fff,stroke:none
    style H fill:#6C757D,color:#fff,stroke:none
    style I fill:#9C7A3C,color:#fff,stroke:none
    style J fill:#6C757D,color:#fff,stroke:none
```

---

## Tecnologias utilizadas

| Tecnologia | Uso no projeto |
| --- | --- |
| Python / Pandas / NumPy | Linguagem do projeto e manipulação dos dados |
| Matplotlib / Seaborn | Visualizações |
| SciPy | Teste de Mann-Whitney entre estações |
| Prophet | Modelo de série temporal com tendência e sazonalidades |
| Scikit-learn | Cálculo do MSE e do RMSE |
| FastAPI | API REST para servir o modelo |
| Docker / Render | Containerização e hospedagem |

---

## Dataset

Aluguéis de bicicleta em Londres, registrados por hora entre 04/01/2015 e 03/01/2017.

**Fonte:** [London bike sharing dataset](https://www.kaggle.com/hmavrodiev/london-bike-sharing-dataset), publicado no Kaggle por hmavrodiev. O arquivo usado aqui tem as colunas renomeadas para português.

| Característica | Detalhe |
| --- | --- |
| Volume | 17.429 registros horários, 17.414 após remover 15 duplicatas |
| Período | 04/01/2015 a 03/01/2017, 730 dias |
| Variável alvo | `contagem`, número de aluguéis na hora |
| Ausentes | 23 valores em `temperatura` e `sensacao_termica`, interpolados linearmente |

| Grupo | Colunas |
| --- | --- |
| Tempo | `data_hora` |
| Clima | `temperatura`, `sensacao_termica`, `umidade`, `velocidade_vento`, `clima` |
| Calendário | `feriado`, `fim_de_semana`, `estacao` |

---

## Análise exploratória

### Demanda ao longo do tempo

![Aluguéis por data](assets/alugueis_por_data.png)
> O total diário repete o mesmo desenho em 2015 e 2016. Os valores extremos de julho e agosto de 2015 coincidem com paralisações do metrô de Londres, segundo pesquisa feita durante o estudo.

### Horário

![Aluguéis por hora](assets/alugueis_por_hora.png)
> Os picos acontecem às 8h e entre 17h e 18h.

![Aluguéis por hora no fim de semana](assets/alugueis_por_hora_fim_de_semana.png)
> No fim de semana o pico vai das 12h às 17h, o que sugere uso para lazer.

### Mês e estação

![Aluguéis por mês](assets/alugueis_por_mes.png)
> Janeiro e fevereiro têm os menores totais. A demanda sobe a partir de março, chega ao máximo em julho e volta a cair em novembro e dezembro.

![Aluguéis por estação](assets/estacao_x_contagem.png)
> Medianas por hora: verão 1.214, outono 898, primavera 823 e inverno 632. Primavera e outono diferem de forma estatisticamente significativa no teste de Mann-Whitney (p = 0,0005).

### Feriados, clima e correlações

Em feriados, a mediana é de 439,5 aluguéis por hora, contra 855 em dias comuns. Em fins de semana, 619 contra 927 nos dias úteis.

![Aluguéis por clima](assets/clima_x_contagem.png)
> Céu limpo soma 7,15 milhões de aluguéis e parcialmente nublado 6,97 milhões. Neve soma 15 mil e chuva com trovoada 8 mil. A soma também reflete quantas horas cada condição ocorreu.

![Correlação](assets/correlacao_heatmap.png)
> Nenhuma variável tem correlação alta com `contagem`. A umidade é a mais forte (-0,46), seguida de temperatura (0,39), sensação térmica (0,37) e vento (0,12). As relações com temperatura, umidade e vento não são lineares.

---

## Modelagem

Os 730 dias foram divididos no tempo: os primeiros 584 para treino e os 146 finais (10/08/2016 a 03/01/2017) para teste.

| Modelo | Configuração | MSE | RMSE (aluguéis/dia) |
| --- | --- | --- | --- |
| Prophet padrão | Treino de 584 dias | 459.421.073 | 21.434 |
| + sazonalidade anual | `yearly_seasonality=True` | 38.405.453 | 6.197 |
| **+ remoção de outliers (escolhido)** | Outliers detectados só no treino, 86 dias removidos | 30.871.892 | **5.556** |

**Prophet padrão.** Com 584 dias, o Prophet não ativa a sazonalidade anual. A previsão continua subindo enquanto os valores reais caem no fim de 2016, porque o modelo confunde a queda sazonal com tendência.

![Prophet padrão](assets/prophet_base.png)

**Sazonalidade anual.** Ativar o componente anual faz a previsão acompanhar a queda de setembro a dezembro de 2016 e reduz o RMSE de 21.434 para 6.197. Com menos de dois anos de dados, o Prophet avisa que a decomposição pode ser instável.

![Prophet com sazonalidade anual](assets/prophet_sazonalidade_anual.png)

![Componentes](assets/componentes_sazonalidade_anual.png)
> A tendência fica quase plana. O ciclo anual tem amplitude de cerca de 11 mil aluguéis, com máximo entre julho e setembro e mínimo entre dezembro e janeiro. No ciclo semanal, a quinta-feira tem o pico e o fim de semana a queda.

**Remoção de outliers.** Os dias fora do intervalo de incerteza do Prophet foram retirados do treino. Detectados com um modelo ajustado na série completa, o RMSE caiu para 5.497, mas esse número usa informação do período de teste. Detectando os outliers só com o treino, o RMSE é 5.556, uma redução de cerca de 10% no RMSE e de 20% no MSE em relação à versão anterior. Esse é o valor de referência.

![Modelo final](assets/modelo_final_previsao.png)
> Pontos pretos são o treino, vermelhos o teste. A faixa azul é o intervalo de incerteza.

**Modelo publicado.** O modelo da API foi treinado nos 730 dias disponíveis, menos 100 dias removidos como outliers, ou seja, 630 dias, com o último em 03/01/2017. As métricas acima vêm da versão treinada só no início da série, então o modelo publicado não tem um teste independente.

---

## Resultados e limitações

A demanda é sazonal e previsível. Sobe de junho a setembro e cai de dezembro a janeiro. Na semana, o uso é maior de terça a quinta e menor no fim de semana, com picos às 8h e entre 17h e 18h nos dias úteis, o que combina com deslocamento entre casa e trabalho.

Com RMSE de cerca de 5,5 mil aluguéis por dia, o modelo serve para planejamento de médio prazo, não para decisões diárias precisas.

**Usos possíveis:**

- Concentrar revisões e reposição de bicicletas entre outubro e maio, antes do pico de junho a agosto
- Reforçar redistribuição e atendimento de terça a quinta e reduzir a escala no fim de semana
- Concentrar campanhas e promoções entre dezembro e fevereiro e nos fins de semana
- Projetar receita usando o intervalo do modelo como cenário pessimista e otimista

**Limitações:**

- O modelo antecipa a queda do fim do ano e subestima a demanda de setembro a novembro de 2016
- O histórico tem dois anos, com 1,6 ano no treino, o que deixa a sazonalidade anual sujeita a sobreajuste
- O modelo usa só o calendário. Feriado, temperatura e demais colunas de clima existem no dataset, mas não entram na previsão
- O RMSE de 5.556 ainda é uma parcela relevante da demanda diária do período de teste
- Datas depois de 03/01/2017 são projeções, e a API recusa datas além de 12 meses depois do fim dos dados
- A faixa provável da API vem de um modelo treinado sem 100 dias atípicos (cerca de 14% da série), e por isso tende a ser mais estreita que a variação real da demanda
- O modelo publicado não tem teste independente, como descrito na seção anterior

---

## API em produção

### Interface

![Interface](assets/interface.png)
> Acesse em: **[https://pedal-predict.onrender.com/](https://pedal-predict.onrender.com/)**

O serviço roda no plano gratuito do Render, que hiberna depois de 15 minutos sem acesso. A primeira requisição depois disso pode levar cerca de um minuto.

### Documentação da API

![Documentação da API](assets/api_docs.png)
> Documentação completa em: **[https://pedal-predict.onrender.com/docs](https://pedal-predict.onrender.com/docs)**

### Exemplo de requisição

```bash
curl -X POST https://pedal-predict.onrender.com/prever \
  -H "Content-Type: application/json" \
  -d '{
    "data_inicio": "2017-01-04",
    "data_fim": "2017-01-10"
  }'
```

### Resposta (resumida, 2 dos 7 dias)

```json
{
  "resumo": {
    "quantidade_dias": 7,
    "total_previsto": 122485,
    "media_diaria": 17498,
    "dia_de_maior_demanda": "2017-01-10",
    "dia_de_menor_demanda": "2017-01-08"
  },
  "dias": [
    {
      "data": "2017-01-04",
      "dia_da_semana": "quarta-feira",
      "previsao": 18994,
      "faixa_provavel": { "minimo": 14954, "maximo": 22693 },
      "confianca": "média",
      "valor_real": null
    },
    {
      "data": "2017-01-05",
      "dia_da_semana": "quinta-feira",
      "previsao": 19045,
      "faixa_provavel": { "minimo": 15286, "maximo": 22999 },
      "confianca": "média",
      "valor_real": null
    }
  ],
  "avisos": [
    "O modelo considera só o calendário (dia da semana e época do ano). Feriados, clima e eventos especiais não entram na previsão.",
    "Dias depois de 03/01/2017 são projeções (confiança média): a incerteza aumenta quanto mais longe a data estiver do fim dos dados."
  ]
}
```

O campo `confianca` vale "alta" para dias dentro do período dos dados e "média" para datas até 12 meses depois. O campo `valor_real` só existe para dias dentro do período dos dados.

### Endpoints disponíveis

| Método | Endpoint | Descrição |
| --- | --- | --- |
| `GET` | `/` | Interface interativa |
| `GET` | `/docs` | Documentação Swagger |
| `GET` | `/limites` | Datas aceitas pela API |
| `POST` | `/prever` | Previsão de aluguéis por dia, até 366 dias por consulta |

---

## Como executar

Com Python 3.11:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

A interface abre em `http://localhost:8000`.

Com Docker:

```bash
docker build -t pedal-predict .
docker run --rm -p 8000:8000 pedal-predict
```

O notebook está em `notebook/cooltra.ipynb` e lê os dados de `dados/bicicletas.csv`.

---

## Estrutura do repositório

```
pedal_predict/
│
├── app/
│   ├── main.py                 # API FastAPI
│   ├── modelo_prophet.json     # Prophet final serializado
│   ├── metadados.json          # Limites de datas da API
│   └── serie_diaria.csv        # Série diária real, com outliers
│
├── assets/                     # Gráficos do notebook e prints da interface
│
├── dados/
│   └── bicicletas.csv          # Dataset
│
├── notebook/
│   └── cooltra.ipynb           # Notebook do projeto
│
├── static/
│   └── index.html              # Interface
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Autor

<a href="https://github.com/Anderson1999DC">
  <img src="https://github.com/Anderson1999DC.png" width="100" style="border-radius:50%">
</a>

**Anderson Coelho**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/anderson-coelho-42671634a/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Anderson1999DC)
