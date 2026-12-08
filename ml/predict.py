"""Funções de previsão para o detector de fraudes do Banco Elas."""

from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODELO = joblib.load(BASE_DIR / "modelo_fraude.joblib")
COLUNAS = joblib.load(BASE_DIR / "colunas.joblib")


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica as mesmas regras de limpeza utilizadas no treinamento."""
    df = df.copy()
    df = df.drop_duplicates()
    df["modalidade"] = df["modalidade"].str.strip().str.lower()
    df = df.dropna(subset=["valor"])
    df["categoria"] = df["categoria"].fillna("nao_informada")
    df = df[df["idade_cliente"].between(18, 100)]
    df = df[df["valor"] > 0]
    df["idade_conta_destino_dias"] = df["idade_conta_destino_dias"].fillna(-1)
    return df


def prever(transacao: dict, limiar: float = 0.3) -> dict:
    """Classifica uma transação e retorna a probabilidade estimada de fraude."""
    campos_obrigatorios = [
        "data_hora", "idade_cliente", "tipo_conta", "tipo_transacao",
        "modalidade", "categoria", "valor", "saldo_antes",
        "destino_novo", "transacoes_24h",
    ]
    ausentes = [campo for campo in campos_obrigatorios if campo not in transacao]
    if ausentes:
        raise ValueError(f"Campos ausentes: {ausentes}")
    if not 0 <= limiar <= 1:
        raise ValueError("O limiar deve estar entre 0 e 1.")

    dados = transacao.copy()
    dados.setdefault("idade_conta_destino_dias", -1)
    df = limpar(pd.DataFrame([dados]))
    if df.empty:
        raise ValueError("Transação inválida após a limpeza dos dados.")

    df["hora"] = pd.to_datetime(df["data_hora"]).dt.hour
    X = df.drop(
        columns=["id_transacao", "conta_origem", "conta_destino", "data_hora", "suspeita"],
        errors="ignore",
    )
    X = pd.get_dummies(X, dtype=int).reindex(columns=COLUNAS, fill_value=0)
    probabilidade = float(MODELO.predict_proba(X)[0, 1])
    suspeita = probabilidade >= limiar
    return {
        "suspeita": suspeita,
        "classificacao": "suspeita" if suspeita else "normal",
        "probabilidade": round(probabilidade, 3),
        "limiar": limiar,
    }
