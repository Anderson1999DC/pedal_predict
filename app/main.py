import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from prophet.serialize import model_from_json
from pydantic import BaseModel, Field

PASTA_APP = Path(__file__).resolve().parent
PASTA_STATIC = PASTA_APP.parent / "static"

# Modelo, metadados e série real, gerados pelo notebook
with open(PASTA_APP / "modelo_prophet.json", encoding="utf-8") as f:
    modelo = model_from_json(f.read())

with open(PASTA_APP / "metadados.json", encoding="utf-8") as f:
    meta = json.load(f)

serie = pd.read_csv(PASTA_APP / "serie_diaria.csv", parse_dates=["ds"])
valores_reais = {d.date(): int(round(v)) for d, v in zip(serie["ds"], serie["y"])}

INICIO_DADOS = date.fromisoformat(meta["inicio_dados"])
FIM_DADOS = date.fromisoformat(meta["fim_dados"])
FIM_PERMITIDO = date.fromisoformat(meta["fim_previsao_permitida"])
MAXIMO_DIAS = 366

DIAS_SEMANA = [
    "segunda-feira", "terça-feira", "quarta-feira", "quinta-feira",
    "sexta-feira", "sábado", "domingo",
]


def br(d: date) -> str:
    return d.strftime("%d/%m/%Y")


app = FastAPI(
    title="API de Previsão de Demanda de Bicicletas",
    description=(
        "Prevê quantos aluguéis de bicicleta devem acontecer por dia, com base no padrão "
        f"histórico de {br(INICIO_DADOS)} a {br(FIM_DADOS)}. "
        f"Aceita datas de {br(INICIO_DADOS)} até {br(FIM_PERMITIDO)} (12 meses após o fim dos dados)."
    ),
)


class Consulta(BaseModel):
    data_inicio: date = Field(
        description="Primeiro dia da consulta, no formato AAAA-MM-DD.", examples=["2016-07-11"]
    )
    data_fim: date = Field(
        description="Último dia da consulta, no formato AAAA-MM-DD. Use a mesma data do início para um único dia.",
        examples=["2016-07-17"],
    )


class FaixaProvavel(BaseModel):
    minimo: int = Field(description="Limite inferior da faixa provável de aluguéis.")
    maximo: int = Field(description="Limite superior da faixa provável de aluguéis.")


class Dia(BaseModel):
    data: date
    dia_da_semana: str
    previsao: int = Field(description="Aluguéis esperados no dia.")
    faixa_provavel: FaixaProvavel
    confianca: str = Field(
        description="'alta': dia dentro do período dos dados. 'média': até 12 meses depois do fim dos dados."
    )
    valor_real: int | None = Field(
        description="Aluguéis que realmente aconteceram. Só existe para dias dentro do período dos dados."
    )


class Resumo(BaseModel):
    quantidade_dias: int
    total_previsto: int
    media_diaria: int
    dia_de_maior_demanda: date
    dia_de_menor_demanda: date


class Resposta(BaseModel):
    resumo: Resumo
    dias: list[Dia]
    avisos: list[str]


@app.get("/limites", summary="Datas aceitas pela API")
def limites():
    return {
        "inicio_dados": meta["inicio_dados"],
        "fim_dados": meta["fim_dados"],
        "fim_previsao_permitida": meta["fim_previsao_permitida"],
        "maximo_dias": MAXIMO_DIAS,
    }


@app.post("/prever", response_model=Resposta, summary="Previsão de aluguéis por dia")
def prever(consulta: Consulta):
    inicio, fim = consulta.data_inicio, consulta.data_fim

    if fim < inicio:
        raise HTTPException(422, "A data final deve ser igual ou posterior à data inicial.")
    if inicio < INICIO_DADOS or fim > FIM_PERMITIDO:
        raise HTTPException(
            422,
            f"Datas fora do intervalo permitido. Use datas de {br(INICIO_DADOS)} até {br(FIM_PERMITIDO)}.",
        )
    if (fim - inicio).days + 1 > MAXIMO_DIAS:
        raise HTTPException(422, f"Escolha no máximo {MAXIMO_DIAS} dias por consulta.")

    datas = pd.date_range(inicio, fim, freq="D")
    np.random.seed(42)  # intervalos reproduzíveis entre chamadas
    previsao = modelo.predict(pd.DataFrame({"ds": datas}))

    dias = []
    for _, linha in previsao.iterrows():
        d = linha["ds"].date()
        dias.append(
            Dia(
                data=d,
                dia_da_semana=DIAS_SEMANA[d.weekday()],
                previsao=max(0, round(linha["yhat"])),
                faixa_provavel=FaixaProvavel(
                    minimo=max(0, round(linha["yhat_lower"])),
                    maximo=max(0, round(linha["yhat_upper"])),
                ),
                confianca="alta" if d <= FIM_DADOS else "média",
                valor_real=valores_reais.get(d),
            )
        )

    maior = max(dias, key=lambda x: x.previsao)
    menor = min(dias, key=lambda x: x.previsao)
    total = sum(x.previsao for x in dias)

    avisos = [
        "O modelo considera só o calendário (dia da semana e época do ano). "
        "Feriados, clima e eventos especiais não entram na previsão."
    ]
    if any(x.confianca == "alta" for x in dias):
        avisos.append(
            f"Dias até {br(FIM_DADOS)} fazem parte dos dados usados no treino: a previsão mostra "
            "o quanto o modelo se ajusta ao que aconteceu, e não uma previsão feita sem ver o resultado."
        )
    if any(x.confianca == "média" for x in dias):
        avisos.append(
            f"Dias depois de {br(FIM_DADOS)} são projeções (confiança média): a incerteza aumenta "
            "quanto mais longe a data estiver do fim dos dados."
        )

    return Resposta(
        resumo=Resumo(
            quantidade_dias=len(dias),
            total_previsto=total,
            media_diaria=round(total / len(dias)),
            dia_de_maior_demanda=maior.data,
            dia_de_menor_demanda=menor.data,
        ),
        dias=dias,
        avisos=avisos,
    )


# Interface web (precisa vir depois das rotas da API)
app.mount("/", StaticFiles(directory=PASTA_STATIC, html=True), name="static")
