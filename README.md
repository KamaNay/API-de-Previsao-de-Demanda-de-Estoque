# API de Previsão de Demanda de Estoque

Pipeline de machine learning de ponta a ponta para prever a demanda diária de varejo: da análise exploratória ao modelo servido por uma API serverless, com histórico e previsões guardados em PostgreSQL. O foco do projeto não é a sofisticação do modelo, e sim a engenharia em volta dele: features sem vazamento de dados, validação temporal correta, comparação honesta contra um baseline e uma API que responde de forma estável e recusa pedidos inválidos com erros claros.

**Resultado:** erro absoluto médio (MAE) 34,5% menor que o de um baseline ingênuo no holdout de 2017. O modelo é servido por uma API na AWS Lambda e monitorado todo dia por uma automação agendada e por um dashboard em Power BI.

![Dashboard: erro do modelo contra o baseline ao longo do tempo](docs/img/dashboard-2-erro-no-tempo.png)

Dataset: [Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only) (Kaggle). São 5 anos de vendas diárias (2013–2017), 10 lojas × 50 itens e 913.000 registros.

## Status

| Etapa | Situação |
|---|---|
| Análise exploratória | Concluída |
| Modelo e avaliação | Concluído |
| Banco de dados (Supabase) e trigger de sincronização | Concluído |
| API de inferência, validada localmente | Concluída |
| Empacotamento para AWS Lambda (layer + função) | Concluído |
| Deploy na AWS Lambda (Function URL protegida por chave de API) | Concluído |
| Automação diária: código da Lambda e testes | Concluído |
| Automação diária: deploy na AWS (EventBridge Scheduler + segunda Lambda) | Concluído, rodando todo dia às 08:00 (America/Sao_Paulo) |
| Dashboard de monitoramento do modelo (Power BI) | Concluído |

A demonstração ao vivo está prevista para ficar disponível até 21 de janeiro de 2027, quando termina o plano gratuito da AWS usado no projeto. Depois disso, o repositório continua reproduzível a partir do código e dos scripts de build.

## Resultados

Modelo avaliado no último trimestre de 2017 (holdout fora da amostra de treino), comparado contra um baseline ingênuo (previsão = venda do mesmo dia da semana anterior):

| Modelo | MAE | RMSE |
|---|---|---|
| Baseline (naive, t-7) | 9,08 | 12,05 |
| **XGBoost** | **5,95** | **7,70** |

**Redução de cerca de 34,5% no erro absoluto médio (MAE)** em relação ao baseline.

## Arquitetura

```mermaid
flowchart LR
    EB["EventBridge<br/>(agendamento diário)"] --> L2["Lambda de automação"]
    L2 -->|"POST /predict/batch"| L1["Lambda de inferência<br/>FastAPI + Mangum"]
    L1 -->|"lê histórico de vendas"| DB[("Supabase<br/>PostgreSQL")]
    L2 -->|"grava previsão e venda real"| DB
    S3[("S3<br/>dados brutos e pacotes de deploy")] -.->|"carga inicial"| DB
    DB -->|"view reporting.predictions"| PBI["Power BI<br/>dashboard"]
```

- **Lambda de inferência:** carrega o modelo uma vez (cold start), lê os últimos 365 dias da série no banco, monta as features com o mesmo código do treino e devolve a previsão do dia seguinte.
- **Supabase (PostgreSQL):** histórico de vendas, previsões e o "relógio" da simulação.
- **S3:** cópia do dataset bruto e área de passagem do pacote de dependências da Lambda.
- **Lambda de automação e EventBridge Scheduler:** uma vez por dia, a Lambda pede as previsões à API, gera a venda real simulada do dia e avança a data da simulação (veja a seção Automação diária). Roda todo dia às 08:00.

### Tempo simulado

O dataset termina em 31/12/2017, então o projeto usa uma data simulada em vez do relógio real. A tabela `sim_state` guarda o último dia com venda real conhecida, e a API prevê sempre o dia seguinte a ele.

### Automação diária

Cada execução de `src/automation/daily_job.py` avança **um dia** da simulação:

1. Lê a data em `sim_state` e o perfil de vendas de 2017.
2. Pede a previsão das 500 séries numa única chamada ao `/predict/batch`. Se a API recusar qualquer série, devolver outra data ou não devolver alguma série, a execução para sem gravar nada.
3. Gera a venda simulada do dia.
4. Numa única transação: trava a linha de `sim_state` (`FOR UPDATE`) e confere se a data é a mesma do passo 1, insere as previsões em `store_pred`, preenche `actual_sales` (o trigger copia o valor para `sales_history`) e avança `sim_state`. Qualquer erro desfaz tudo, e duas execuções simultâneas não avançam o mesmo dia duas vezes.

**Venda simulada.** O valor esperado de cada série é o nível médio dela em 2017 multiplicado por um fator do dia da semana e por um fator do mês, ambos calculados com os dados de 2017. A variação vem de um sorteio de Poisson (adequado para contagens), com semente definida por loja, item e data: reexecutar o mesmo dia gera o mesmo valor. O perfil usa só 2017, então as vendas simuladas que entram no banco depois nunca realimentam o próprio perfil.

Como o gerador não conhece nada além de 2017, o MAE ao longo do tempo no dashboard **mostra o fluxo de monitoramento funcionando, não o desempenho do modelo em produção**. A medida de qualidade do modelo é o resultado do holdout.

**Agendamento.** Um EventBridge Scheduler (`0 8 * * ? *`, fuso America/Sao_Paulo) dispara a Lambda `demanda-automacao` uma vez por dia, sem tentativas automáticas. Se uma execução falhar, o dia fica sem previsão e nada é gravado pela metade, por causa da transação do passo 4.

## Banco de dados

| Tabela | Conteúdo |
|---|---|
| `sales_history` | Histórico real de vendas por loja, item e dia. Carga inicial com as 913.000 linhas do dataset. |
| `store_pred` | Previsões geradas, com a venda real preenchida depois que o dia acontece. Permite calcular MAE e RMSE ao longo do tempo. |
| `sim_state` | Uma única linha com a data simulada atual. |
| `reporting.predictions` (view) | Fonte do dashboard: previsto, real e erro por série e dia, com o erro do baseline ingênuo (t-7) no mesmo dia. |

Um **trigger** em `store_pred` (`AFTER UPDATE`) copia a venda real para `sales_history` assim que `actual_sales` é preenchido, usando `ON CONFLICT DO UPDATE` para que reprocessar o mesmo dia atualize a linha em vez de duplicá-la. Foi uma escolha deliberada: a sincronização vale para qualquer cliente que escreva na tabela, e não depende de cada script lembrar de gravar nas duas tabelas. O custo é que essa lógica fica no banco e não no código Python, por isso ela é documentada aqui e versionada em `sql/schema.sql`.

O dashboard lê o banco com o usuário `powerbi_reader`, que só tem `SELECT` na view `reporting.predictions`: não enxerga as tabelas, não grava e não cria objetos. A view fica num schema próprio, fora da API pública do Supabase.

O SQL completo (tabelas, chaves, índice, trigger, RLS, view do dashboard, usuário de leitura e estado inicial) está em [`sql/schema.sql`](sql/schema.sql), igual ao banco em produção.

## Dashboard de monitoramento

O dashboard em Power BI ([`powerbi/previsao_estoque.pbix`](powerbi/previsao_estoque.pbix), três páginas, com PDF em [`powerbi/previsao_estoque.pdf`](powerbi/previsao_estoque.pdf)) lê a view `reporting.predictions` em modo Import, pelo pooler do Supabase e com o usuário `powerbi_reader`. O tema visual está em [`powerbi/tema-previsao-demanda.json`](powerbi/tema-previsao-demanda.json). Para atualizar os dados é preciso ter acesso ao banco; as imagens abaixo mostram o resultado.

![Página 1: previsto contra real por dia](docs/img/dashboard-1-monitoramento.png)

![Página 2: erro do modelo e do baseline ao longo do tempo](docs/img/dashboard-2-erro-no-tempo.png)

![Página 3: erro por loja e por item](docs/img/dashboard-3-loja-e-item.png)

**Como ler.**

- Cores fixas em todas as páginas: azul é o modelo, laranja é o baseline (t-7), cinza é a venda real, e a linha cinza tracejada é o MAE do holdout (5,95).
- Medidas em DAX: MAE, RMSE, WAPE, viés (previsto menos real) e ganho sobre o baseline, calculado como 1 − MAE do modelo / MAE do baseline.
- Nos 8 dias simulados das capturas (01/01 a 08/01/2018, 500 séries por dia), o MAE foi 5,16, o ganho sobre o baseline foi 34,6% e o RMSE foi 6,66 contra 10,39 do baseline. O ganho acompanha o do holdout (34,5%).
- O erro absoluto cresce com o volume de vendas do item (página 3), por isso a comparação entre lojas usa também a WAPE.

**O viés positivo vem do simulador, não do modelo.** Nos dias simulados o modelo prevê em média cerca de 4% acima do real, mas no holdout de 2017 o viés é praticamente zero. A venda simulada usa o nível médio de 2017 sem crescimento anual, enquanto os dados reais cresceram 3,9% de 2016 para 2017 e o modelo projeta essa tendência para 2018. A comparação com janeiro de 2017, por dia da semana, confirma:

| Primeiros 8 dias de 2018 | Em relação a janeiro de 2017 |
|---|---|
| Previsão do modelo | 2% a 5% acima (cerca de 4% em média) |
| Venda simulada | de 2% abaixo a 2% acima (cerca de 0% em média) |

O dashboard mostrou o desvio e a investigação encontrou a causa, que é o uso esperado do monitoramento.

## API

| Endpoint | O que faz |
|---|---|
| `POST /predict` | Previsão do dia seguinte para uma série (loja, item) |
| `POST /predict/batch` | Previsão do dia seguinte para até 1.000 séries numa chamada |

A data prevista vem de `sim_state`, não do cliente.

### Autenticação

Toda requisição precisa do cabeçalho `x-api-key`, com o mesmo valor da variável de ambiente `API_KEY` do servidor. Sem o cabeçalho, com a chave errada ou sem `API_KEY` configurada no servidor, a API responde 403. A chave é comparada com `secrets.compare_digest`, para o tempo de resposta não revelar partes dela.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "x-api-key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"store": 1, "item": 1}'
```

### `POST /predict`

```json
{ "store": 1, "item": 1 }
```

Resposta:

```json
{
  "store": 1,
  "item": 1,
  "prediction_date": "2018-01-01",
  "demand_forecast": 12.746395111083984
}
```

### `POST /predict/batch`

Recebe de 1 a 1.000 séries, sem pares repetidos. O histórico de todas é lido numa única consulta, e o modelo prevê todas de uma vez.

```json
{
  "series": [
    { "store": 1, "item": 1 },
    { "store": 99, "item": 1 }
  ]
}
```

Uma série com problema não derruba o lote: as válidas vêm em `predictions` e as demais em `errors`, com o motivo. Com o corpo válido, o status é 200 mesmo que nenhuma série possa ser prevista, então o cliente deve sempre conferir `errors`.

```json
{
  "prediction_date": "2018-01-01",
  "predictions": [
    { "store": 1, "item": 1, "demand_forecast": 12.746395111083984 }
  ],
  "errors": [
    { "store": 99, "item": 1, "reason": "unknown_category" }
  ]
}
```

| `reason` | Significado |
|---|---|
| `unknown_category` | Loja ou item que o modelo não conhece |
| `empty_history` | Nenhuma venda no banco para a série |
| `incomplete_history` | A série não tem os 365 dias consecutivos terminando na data simulada |
| `feature_row_mismatch` | A série passou na validação, mas a linha de features não foi gerada |

### Códigos de erro

| Status | Quando acontece |
|---|---|
| 403 | Chave de API ausente, inválida ou não configurada no servidor |
| 422 | Corpo fora do formato. No lote, também lista vazia, mais de 1.000 séries ou pares repetidos. No `/predict`, também loja ou item desconhecido e histórico vazio ou incompleto |
| 500 | `sim_state` sem a linha inicial; no `/predict`, linha de features montada para o dia errado |
| 503 | Banco indisponível depois de 3 tentativas de conexão |

O histórico precisa ter exatamente 365 dias consecutivos terminando na data simulada. Sem isso, o `lag_365` ficaria deslocado e a API responderia com a previsão de outro dia sem avisar, então ela recusa a série em vez de arriscar.

## Principais insights da análise exploratória

- **Padrão semanal claro:** as vendas crescem de segunda-feira (média 41,4) até domingo (média 62,1).
- **Sazonalidade anual:** pico em julho (média 67,0) e vale em janeiro (35,5).
- **Tendência de crescimento:** cerca de 35% de aumento na média entre 2013 e 2017, com desaceleração nos últimos anos.
- **Hierarquia estável entre lojas:** a loja 2 vende mais em todos os 5 anos e a loja 7 vende menos em todos os 5 anos. Todas as lojas crescem juntas, o que indica um efeito estrutural de loja separado da tendência geral.
- **Demanda regular:** 0% dos dias têm venda zero, o que valida uma regressão direta, sem técnicas para demanda esparsa.
- **Outlier investigado, não descartado:** a maior venda (231 unidades) caiu na loja 2, num domingo de julho, a combinação dos três fatores de maior volume, e não é um erro de dado.

## Principais decisões técnicas

**Modelagem**
- **Split temporal, não aleatório.** Treino com tudo antes de 01/10/2017 e teste no último trimestre. Embaralhar vazaria informação do futuro para o passado.
- **Features sem vazamento.** Lags (7, 14 e 365 dias) e médias móveis (7 e 14 dias) são calculados por `(store, item)`, com `shift` antes do `rolling`, para a janela nunca atravessar de uma série para outra nem incluir o dia previsto.
- **`store` e `item` como categorias, com a lista de categorias fixada e salva junto do modelo.** Sem isso, uma requisição com uma única linha receberia códigos categóricos diferentes dos do treino, e o modelo erraria sem lançar erro.
- **API nativa do XGBoost** (`xgb.train` e `DMatrix`) no lugar do wrapper do scikit-learn, para não carregar o scikit-learn no pacote da Lambda.
- **Baseline avaliado na mesma janela do modelo**, para a comparação ser justa.
- **Sem `early_stopping_rounds`.** Usar o conjunto de teste como `eval_set` deixaria o teste influenciar o número de árvores. Fazer isso direito exigiria um conjunto de validação separado.
- **Modelo exportado como bundle** (`model`, `feature_columns`, `test_start` e `categories`), para qualquer ambiente saber quais colunas usar e em qual ordem.

**Engenharia**
- **Uma única fonte para o código de features.** `src/features.py` é usado no treino e na API. Um script (`scripts/sync_shared_code.py`) copia o arquivo para a pasta da Lambda, e a cópia nunca é editada à mão. Isso evita o desvio entre treino e produção. Testes automatizados (`tests/test_features.py`) garantem que a linha de features montada pela API é idêntica à calculada pelo pipeline de treino, que lags e médias móveis nunca cruzam de uma série para outra nem incluem o dia previsto, e que a validação de séries recusa histórico vazio ou incompleto.
- **Janela de histórico derivada dos lags.** `HISTORY_DAYS = max(LAGS)` mora em `features.py` e é usado pela query, pela validação e pelo cálculo, então mudar um lag não deixa os três desencontrados.
- **Conexão com o banco tolerante a falhas.** `autocommit` (a API só lê), reabertura da conexão e até 3 tentativas apenas para erros de conexão. Um erro de SQL não é repetido, porque falharia do mesmo jeito. A falha final vira um erro próprio que a API traduz em 503, sem vazar detalhes internos.
- **Pooler do Supabase em modo transaction.** A conexão direta do plano gratuito usa IPv6, e uma Lambda fora de VPC só tem saída IPv4. O pooler compartilhado é IPv4 e gratuito.
- **Caminhos resolvidos a partir do arquivo** (`pathlib`), nunca como strings relativas ao terminal.
- **Credenciais só em variável de ambiente** (`DATABASE_URL`), fora do Git.

**Custo**
- **Arquitetura serverless, sem EC2 nem RDS**, para não manter servidor ou banco gerenciado ligado na AWS. O PostgreSQL fica no plano gratuito do Supabase.
- **Zip + Lambda Layers em vez de imagem de container.** A imagem exigiria o Amazon ECR, que não tem camada gratuita permanente.
- **`xgboost-cpu` no layer.** O pacote `xgboost` completo estouraria o limite de 250 MB da Lambda. O XGBoost exige o scipy em tempo de execução, então ele entra no layer.

## Como rodar

**1. Ambiente e treino**

Baixe o `train.csv` no [Kaggle](https://www.kaggle.com/c/demand-forecasting-kernels-only) e coloque em `data/` (o arquivo não é versionado).

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
python src/train.py
```

Isso gera `artifacts/model.pkl` (modelo e metadados) e `artifacts/metrics.json`. A pasta `artifacts/` precisa existir antes do treino.

**2. Banco de dados**

Crie um projeto no Supabase, rode `sql/schema.sql` no SQL Editor e carregue o histórico:

```bash
python scripts/backfill_sales_history.py
```

Crie um arquivo `.env` na raiz com a connection string do pooler do Supabase:

```
DATABASE_URL=postgresql://postgres.<ref-do-projeto>:<senha>@aws-0-<regiao>.pooler.supabase.com:6543/postgres
API_KEY=<uma-chave-longa-e-aleatória>
```

Para gerar uma chave: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

**3. API local**

```bash
python scripts/sync_shared_code.py
cd src/lambda_api
uvicorn handler:app --reload
```

A documentação interativa fica em `http://127.0.0.1:8000/docs`. Nela, preencha o campo `x-api-key` de cada requisição.

**4. Pacotes para a Lambda**

```bash
python scripts/build_lambda.py
```

Gera `build/layer.zip` (dependências para Linux e Python 3.12), `build/function.zip` (API: código e modelo) e `build/automation.zip` (Lambda de automação). O script falha se o total passar do limite de 250 MB da Lambda. Tamanhos atuais: layer de cerca de 224 MB descompactado (70 MB de zip) e função de cerca de 6 MB, total de aproximadamente 230 MB.

Na Lambda (Python 3.12), o handler é `handler.handler`, e `DATABASE_URL` e `API_KEY` são configuradas como variáveis de ambiente da função.

A Lambda de automação usa o mesmo layer. Configure o handler `daily_job.handler`, as variáveis `DATABASE_URL`, `API_KEY` e `API_URL` (a Function URL da API) e timeout de 120 segundos. No EventBridge, agende uma execução por dia e defina zero tentativas automáticas, para uma nova tentativa não avançar a simulação de novo caso o resultado da primeira se perca.

**5. Testes**

```bash
pip install -r requirements-lambda.txt pytest httpx
python scripts/sync_shared_code.py
pytest -q
```

Os testes rodam sem banco e sem rede. Os da API usam o modelo real, copiado para `src/lambda_api` pelo `sync_shared_code.py`, e as mesmas dependências da Lambda. O banco é substituído por dados falsos, e qualquer tentativa de conexão real falha. O CI (`.github/workflows/ci.yml`) roda `ruff` e `pytest` a cada push.

| Arquivo | O que garante |
|---|---|
| `test_features.py` | Lags e médias móveis não cruzam séries nem incluem o dia previsto; a linha de features da API é igual à do treino; o lote dá o mesmo resultado que a previsão individual |
| `test_api.py` | Respostas 200, 403, 422, 500 e 503 dos dois endpoints; série inválida não derruba o lote; loja desconhecida é recusada antes de ir ao banco; erro de conexão é repetido com conexão nova, e erro de SQL não |
| `test_automation.py` | Venda simulada determinística e coerente com o perfil; a automação recusa resposta da API com data errada, série faltando ou com erro |

## Estrutura do projeto

```
.
├── data/
│   └── train.csv                    # dataset bruto (baixar do Kaggle, não versionado)
├── notebooks/
│   └── 01_eda.ipynb                 # análise exploratória
├── src/
│   ├── features.py                  # engenharia de features (fonte única)
│   ├── train.py                     # split, baseline, treino, avaliação, exportação
│   ├── automation/
│   │   └── daily_job.py             # Lambda diária: previsão, venda simulada e avanço da data
│   └── lambda_api/
│       ├── handler.py               # API FastAPI + Mangum
│       ├── db.py                    # acesso ao PostgreSQL
│       ├── inference.py             # monta a linha de features de uma previsão
│       ├── schemas.py               # contrato de entrada e saída
│       ├── features.py              # cópia gerada (não editar)
│       └── model.pkl                # cópia gerada (não versionada)
├── scripts/
│   ├── backfill_sales_history.py    # carga inicial do histórico
│   ├── sync_shared_code.py          # copia features.py e model.pkl para a Lambda
│   └── build_lambda.py              # gera layer.zip e function.zip
├── artifacts/
│   ├── model.pkl                    # modelo e metadados (versionado: é o que vai para a Lambda)
│   └── metrics.json                 # métricas de avaliação
├── sql/
│   └── schema.sql                   # tabelas, trigger, RLS, view do dashboard e usuário de leitura
├── powerbi/
│   ├── previsao_estoque.pbix        # dashboard (3 páginas)
│   ├── previsao_estoque.pdf         # exportação do dashboard
│   └── tema-previsao-demanda.json   # tema de cores e fontes
├── docs/
│   └── img/                         # capturas do dashboard usadas neste README
├── requirements.txt                 # ambiente de desenvolvimento
├── tests/
│   ├── test_features.py             # features, paridade treino/API e validação de séries
│   ├── test_api.py                  # endpoints HTTP e reconexão com o banco
│   └── test_automation.py           # venda simulada e checagens da automação
├── pytest.ini
├── requirements-lambda.txt          # dependências da Lambda
└── README.md
```

## Limitações conhecidas

- O modelo não é retreinado conforme a simulação avança. Como `year` é uma feature e o treino só viu 2013–2017, as previsões para 2018 em diante tratam o ano como o mais recente já visto.
- O monitoramento mostra um viés positivo de cerca de 4% nos dias simulados, que vem do simulador (sem crescimento anual) e não do modelo; ver a seção do dashboard.
- A venda "real" da simulação diária é gerada sinteticamente a partir do perfil de 2017, então o monitoramento de acurácia no banco mostra o funcionamento do fluxo, e não o desempenho em dados de produção reais.
- A transação da automação (gravação no banco e trava de `sim_state`) não tem teste automatizado: foi validada executando a Lambda contra o banco real.

## Próximos passos

- Alarme no CloudWatch para falhas da Lambda de automação: o agendamento não repete execuções (de propósito, para não avançar a simulação duas vezes), então hoje um dia com erro só aparece no banco.
- Incluir crescimento anual no simulador de vendas, para o monitoramento refletir melhor um cenário de produção.
- Retreinar o modelo conforme a simulação avança.
