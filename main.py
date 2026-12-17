"""Deriv Even/Odd AI - Neural V3 com votação majoritária igualitária 4/6.

Compatibilidade:
- Mantem os endpoints /api/accounts e /api/otp usados pelo painel atual.
- Serve a interface em /static/index.html.
- Disponibiliza a API neural em /api/neural/seed, /tick, /state, /settings, /forecasts e /reset.
- O motor estatistico/neural e executado no servidor, sem negociar por conta propria.
- As operacoes continuam sendo iniciadas pelo painel e devem permanecer em DEMO.

IMPORTANTE:
O painel precisa enviar o historico e cada tick para /api/neural/* para utilizar
as seis redes. Apenas substituir este main.py nao liga automaticamente o fluxo
WebSocket do navegador ao motor neural; use a versao de index.html integrada.

Persistencia:
- Pesos, metricas e historico recente sao salvos em JSON local.
- Em hospedagem com sistema de arquivos efemero, uma nova instancia/deploy pode
  apagar esse arquivo. Para persistencia duravel, configure um Render Disk ou DB.
- Nenhum PAT, senha ou OTP e persistido neste arquivo.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import httpx
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator


# =============================================================================
# Configuracao geral
# =============================================================================

API_BASE = "https://api.derivws.com"
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

WINDOWS: tuple[int, ...] = (10, 25, 50, 75, 100, 1000)
SYMBOLS = {"R_10", "R_25", "R_50", "R_75", "R_100"}
FEATURE_COUNT = 19
HIDDEN_UNITS = 8
MIN_EVALUATIONS = 250
MAJORITY_VOTES_REQUIRED = 4
DECISION_POLICY_VERSION = 2
ROLLING_SIZE = 250
MIN_CORRELATION_SAMPLES = 100
CORRELATION_REFRESH_EVERY = 10
ARCHITECTURE_VERSION = 3
MAX_CLIENTS = 64
MAX_TICKS_PER_SEED = 1000
MAX_TICK_BATCH = 30

# Cada janela recebe escalas internas e hiperparametros próprios. As entradas
# usam 19 dimensoes, com mascaras de caracteristicas especificas por janela.
# horizontes usados para construir as características são diferentes.
WINDOW_PROFILES: dict[int, dict[str, Any]] = {
    10: {"scales": (2, 5, 10), "features": (0, 1, 4, 7, 8, 9, 10, 13, 18), "name": "microestrutura e transições imediatas", "lr": 0.0090, "l2": 0.0008, "momentum": 0.76},
    25: {"scales": (3, 10, 25), "features": (0, 1, 2, 4, 5, 7, 8, 9, 10, 12, 18), "name": "transições e sequências curtas", "lr": 0.0095, "l2": 0.0007, "momentum": 0.79},
    50: {"scales": (5, 20, 50), "features": (0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 16, 17), "name": "estrutura intermediária e distribuição", "lr": 0.0100, "l2": 0.0006, "momentum": 0.82},
    75: {"scales": (5, 25, 75), "features": (0, 2, 3, 5, 6, 10, 11, 12, 13, 16, 18), "name": "mudança de regime e dispersão", "lr": 0.0085, "l2": 0.0007, "momentum": 0.84},
    100: {"scales": (10, 40, 100), "features": (0, 2, 3, 5, 6, 11, 12, 13, 14, 15, 16, 17, 18), "name": "estabilidade e distribuição ampla", "lr": 0.0080, "l2": 0.0008, "momentum": 0.86},
    1000: {"scales": (25, 100, 1000), "features": (0, 3, 6, 11, 12, 13, 14, 15, 16, 17, 18), "name": "contexto histórico e regime longo", "lr": 0.0060, "l2": 0.0010, "momentum": 0.88},
}

APP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
ACCOUNT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
CLIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
HTTP_TIMEOUT = httpx.Timeout(20.0, connect=8.0)

STATE_FILE = Path(
    os.getenv("NEURAL_STATE_PATH", "/var/data/deriv_evenodd_neural_state.json")
)
FALLBACK_STATE_FILE = Path("/tmp/deriv_evenodd_neural_state.json")
PREDICTION_DB_FILE = Path(
    os.getenv("NEURAL_DB_PATH", "/var/data/deriv_evenodd_predictions.sqlite3")
)
FALLBACK_PREDICTION_DB_FILE = Path("/tmp/deriv_evenodd_predictions.sqlite3")
MAX_FORECAST_PAGE = 100

if not STATIC_DIR.is_dir():
    raise RuntimeError(
        f"Pasta obrigatoria nao encontrada: {STATIC_DIR}. "
        "Coloque index.html dentro de static/."
    )

app = FastAPI(
    title="Deriv Even/Odd AI",
    version="3.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# =============================================================================
# Modelos de validacao de entrada
# =============================================================================

class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    token: str = Field(min_length=10, max_length=4096)
    app_id: str = Field(min_length=1, max_length=128)

    @field_validator("token")
    @classmethod
    def validate_token(cls, value: str) -> str:
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("O token PAT nao pode estar vazio nem conter espacos.")
        return value

    @field_validator("app_id")
    @classmethod
    def validate_app_id(cls, value: str) -> str:
        if not APP_ID_PATTERN.fullmatch(value):
            raise ValueError("Formato de App ID invalido. Use o ID da aplicacao Deriv, sem espacos.")
        return value


class OTPRequest(Credentials):
    account_id: str = Field(min_length=4, max_length=64)

    @field_validator("account_id")
    @classmethod
    def validate_account_id(cls, value: str) -> str:
        if not ACCOUNT_ID_PATTERN.fullmatch(value):
            raise ValueError("Formato do identificador da conta invalido.")
        return value


class NeuralBase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    client_id: str = Field(min_length=8, max_length=80)
    symbol: str = Field(min_length=2, max_length=16)

    @field_validator("client_id")
    @classmethod
    def validate_client_id(cls, value: str) -> str:
        if not CLIENT_ID_PATTERN.fullmatch(value):
            raise ValueError("Identificador de sessao invalido.")
        return value

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str) -> str:
        if value not in SYMBOLS:
            raise ValueError("Ativo nao permitido neste projeto.")
        return value


class NeuralSeedRequest(NeuralBase):
    digits: list[StrictInt] = Field(min_length=1, max_length=MAX_TICKS_PER_SEED)

    @field_validator("digits")
    @classmethod
    def validate_digits(cls, values: list[int]) -> list[int]:
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 9 for v in values):
            raise ValueError("O historico deve conter somente digitos inteiros de 0 a 9.")
        return values


class NeuralTickRequest(NeuralBase):
    seq: int = Field(strict=True, ge=1, le=2**63 - 1)
    digit: int = Field(strict=True, ge=0, le=9)

    @field_validator("digit")
    @classmethod
    def validate_digit(cls, value: int) -> int:
        if isinstance(value, bool):
            raise ValueError("Digito invalido.")
        return value


class NeuralTickBatchRequest(NeuralBase):
    seq_start: int = Field(strict=True, ge=1, le=2**63 - MAX_TICK_BATCH)
    digits: list[StrictInt] = Field(min_length=1, max_length=MAX_TICK_BATCH)

    @field_validator("digits")
    @classmethod
    def validate_digits(cls, values: list[int]) -> list[int]:
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 9 for v in values):
            raise ValueError("O lote deve conter somente dígitos inteiros de 0 a 9.")
        return values


class NeuralStateRequest(NeuralBase):
    pass


class NeuralResetRequest(NeuralBase):
    reset_weights: bool = False


class NeuralSettingsRequest(NeuralBase):
    require_brier_improvement: bool = True


class NeuralForecastRequest(NeuralBase):
    limit: int = Field(default=25, ge=1, le=MAX_FORECAST_PAGE)


# =============================================================================
# API REST Deriv - preserva o fluxo de autenticacao que ja funcionava
# =============================================================================


def _headers(token: str, app_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Deriv-App-ID": app_id,
        "Accept": "application/json",
    }


def _extract_error_message(body: Any) -> str | None:
    if not isinstance(body, dict):
        return None
    errors = body.get("errors")
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        message = errors[0].get("message")
        if isinstance(message, str) and message.strip():
            return " ".join(message.split())[:220]
    return None


def _upstream_http_error(response: httpx.Response, body: Any) -> HTTPException:
    code = response.status_code
    message = _extract_error_message(body)
    if code == 401:
        detail = "A Deriv nao autorizou o pedido. Confira o Token PAT e o App ID da aplicacao."
    elif code == 403:
        detail = "A Deriv negou o acesso. Confira a permissao trade do Token PAT."
    elif code == 404:
        detail = "A conta ou o recurso nao foi encontrado na Deriv."
    elif code == 429:
        detail = "A Deriv limitou temporariamente as requisicoes. Aguarde e tente novamente."
    elif 400 <= code < 500:
        detail = message or f"A Deriv recusou os parametros (HTTP {code})."
    else:
        detail = "A API da Deriv apresentou uma falha temporaria."
    local_code = code if 400 <= code < 500 else status.HTTP_502_BAD_GATEWAY
    return HTTPException(status_code=local_code, detail=detail)


def _parse_json_response(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="A Deriv devolveu uma resposta que nao esta em JSON.",
        ) from exc


def _account_records(body: Any) -> list[dict[str, Any]]:
    if not isinstance(body, dict):
        raise HTTPException(status_code=502, detail="Formato inesperado na resposta de contas da Deriv.")

    data = body.get("data", body)
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        if isinstance(data.get("accounts"), list):
            records = data["accounts"]
        elif isinstance(data.get("items"), list):
            records = data["items"]
        elif data.get("account_id") or data.get("id"):
            records = [data]
        elif isinstance(data.get("data"), list):
            records = data["data"]
        else:
            raise HTTPException(status_code=502, detail="A resposta de contas da Deriv nao contem uma lista reconhecivel.")
    else:
        raise HTTPException(status_code=502, detail="Formato inesperado na resposta de contas da Deriv.")

    return [item for item in records if isinstance(item, dict)]


def _is_demo_account(account: dict[str, Any]) -> bool:
    account_type = str(
        account.get("account_type")
        or account.get("type")
        or account.get("accountType")
        or ""
    ).strip().lower()
    return (
        account_type == "demo"
        or account.get("is_demo") is True
        or account.get("is_virtual") is True
        or account.get("isDemo") is True
    )


def _normalise_demo_accounts(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    demos: list[dict[str, str]] = []
    seen: set[str] = set()
    for account in records:
        if not _is_demo_account(account):
            continue
        raw_id = account.get("account_id") or account.get("id") or account.get("accountId")
        if raw_id is None:
            continue
        account_id = str(raw_id).strip()
        if not ACCOUNT_ID_PATTERN.fullmatch(account_id) or account_id in seen:
            continue
        seen.add(account_id)
        currency = account.get("currency") or ""
        name = account.get("account_name") or account.get("name") or account.get("label") or "Conta demonstracao"
        demos.append({
            "account_id": account_id,
            "account_type": "demo",
            "currency": str(currency),
            "name": str(name),
        })
    return demos


async def _fetch_accounts(token: str, app_id: str) -> list[dict[str, Any]]:
    try:
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            follow_redirects=False,
            trust_env=True,
        ) as client:
            response = await client.get(
                f"{API_BASE}/trading/v1/options/accounts",
                headers=_headers(token, app_id),
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="A Deriv demorou para responder. Tente novamente.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Nao foi possivel conectar a API da Deriv.") from exc

    body = _parse_json_response(response)
    if not response.is_success:
        raise _upstream_http_error(response, body)
    return _account_records(body)


# =============================================================================
# Rede neural multijanelas - 6 MLPs independentes + ensemble adaptativo
# =============================================================================


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _sigmoid(value: float) -> float:
    if not math.isfinite(value):
        raise ArithmeticError("Entrada nao finita na funcao sigmoid.")
    value = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return math.fsum(values) / len(values)


def _std(values: list[float], mean_value: float) -> float:
    if not values:
        return 0.0
    variance = math.fsum((x - mean_value) ** 2 for x in values) / len(values)
    return math.sqrt(max(0.0, variance))


def _pearson(values_a: list[float], values_b: list[float]) -> float | None:
    """Correlacao de Pearson; retorna None quando nao existe variacao suficiente."""
    if len(values_a) != len(values_b) or len(values_a) < 3:
        return None
    mean_a = _mean(values_a)
    mean_b = _mean(values_b)
    centered_a = [v - mean_a for v in values_a]
    centered_b = [v - mean_b for v in values_b]
    sum_a = math.fsum(v * v for v in centered_a)
    sum_b = math.fsum(v * v for v in centered_b)
    if sum_a <= 1e-15 or sum_b <= 1e-15:
        return None
    covariance = math.fsum(a * b for a, b in zip(centered_a, centered_b))
    value = covariance / math.sqrt(sum_a * sum_b)
    if not math.isfinite(value):
        return None
    return max(-1.0, min(1.0, value))


def _matrix_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcula diagnosticos pareados a partir de previsoes já resolvidas."""
    complete: list[dict[str, Any]] = []
    for row in rows:
        modules = row.get("modules")
        actual = row.get("actual_parity")
        if not isinstance(modules, list) or actual not in ("EVEN", "ODD"):
            continue
        by_window: dict[int, dict[str, Any]] = {}
        for item in modules:
            if not isinstance(item, dict):
                continue
            try:
                window = int(item.get("window"))
                probability = float(item.get("p_even"))
                weight = float(item.get("ensemble_weight", 0.0))
            except (TypeError, ValueError):
                continue
            if window in WINDOWS and math.isfinite(probability) and 0.0 <= probability <= 1.0 and math.isfinite(weight) and weight >= 0:
                by_window[window] = {"p_even": probability, "weight": weight}
        if all(window in by_window for window in WINDOWS):
            complete.append({
                "modules": by_window,
                "actual": 1 if actual == "EVEN" else 0,
                "ensemble_p_even": float(row.get("p_even", 0.5)),
            })

    sample_count = len(complete)
    probability_vectors = {
        window: [item["modules"][window]["p_even"] for item in complete]
        for window in WINDOWS
    }
    signal_vectors = {
        window: [1.0 if value >= 0.5 else 0.0 for value in probability_vectors[window]]
        for window in WINDOWS
    }
    error_vectors = {
        window: [1.0 if int(signal) != item["actual"] else 0.0
                 for signal, item in zip(signal_vectors[window], complete)]
        for window in WINDOWS
    }

    def build_matrix(vectors: dict[int, list[float]], mode: str) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for left in WINDOWS:
            values: list[float | None] = []
            for right in WINDOWS:
                a = vectors[left]
                b = vectors[right]
                if sample_count == 0:
                    value = None
                elif mode == "agreement":
                    value = _mean([1.0 if x == y else 0.0 for x, y in zip(a, b)])
                else:
                    value = _pearson(a, b)
                    if left == right and value is None and sample_count >= 3:
                        value = 1.0 if _std(a, _mean(a)) <= 1e-15 else 1.0
                values.append(value)
            output.append({"window": left, "values": values})
        return output

    probability_corr = build_matrix(probability_vectors, "pearson")
    signal_agreement = build_matrix(signal_vectors, "agreement")
    error_corr = build_matrix(error_vectors, "pearson")
    # Co-erro e uma estatistica conjunta: P(rede A erra E rede B erra).
    co_error = []
    for left in WINDOWS:
        values = []
        for right in WINDOWS:
            if sample_count:
                values.append(_mean([x * y for x, y in zip(error_vectors[left], error_vectors[right])]))
            else:
                values.append(None)
        co_error.append({"window": left, "values": values})

    module_metrics: list[dict[str, Any]] = []
    if sample_count:
        full_brier_values = [(item["ensemble_p_even"] - item["actual"]) ** 2 for item in complete]
        full_hit_values = [1.0 if ((item["ensemble_p_even"] >= 0.5) == (item["actual"] == 1)) else 0.0 for item in complete]
        full_brier = _mean(full_brier_values)
        full_accuracy = _mean(full_hit_values)
        for window in WINDOWS:
            probabilities = probability_vectors[window]
            errors = error_vectors[window]
            module_brier = _mean([(p - item["actual"]) ** 2 for p, item in zip(probabilities, complete)])
            module_accuracy = 1.0 - _mean(errors)
            loo_briers: list[float] = []
            loo_hits: list[float] = []
            for item in complete:
                other_items = [item["modules"][w] for w in WINDOWS if w != window]
                weight_total = math.fsum(max(0.0, x["weight"]) for x in other_items)
                if weight_total <= 1e-12:
                    leave_one_out_p = _mean([x["p_even"] for x in other_items])
                else:
                    leave_one_out_p = math.fsum(x["p_even"] * max(0.0, x["weight"]) for x in other_items) / weight_total
                loo_briers.append((leave_one_out_p - item["actual"]) ** 2)
                loo_hits.append(1.0 if ((leave_one_out_p >= 0.5) == (item["actual"] == 1)) else 0.0)
            pair_corr = [
                abs(probability_corr[WINDOWS.index(window)]["values"][j])
                for j, other in enumerate(WINDOWS)
                if other != window and probability_corr[WINDOWS.index(window)]["values"][j] is not None
            ]
            contribution_delta = _mean(loo_briers) - full_brier
            accuracy_delta = full_accuracy - _mean(loo_hits)
            module_metrics.append({
                "window": window,
                "accuracy": module_accuracy,
                "brier": module_brier,
                "samples": sample_count,
                "average_abs_probability_correlation": _mean(pair_corr) if pair_corr else None,
                "average_positive_probability_correlation": _mean([
                    max(0.0, float(probability_corr[WINDOWS.index(window)]["values"][j]))
                    for j, other in enumerate(WINDOWS)
                    if other != window and probability_corr[WINDOWS.index(window)]["values"][j] is not None
                ]) if pair_corr else None,
                "average_negative_probability_correlation": _mean([
                    abs(min(0.0, float(probability_corr[WINDOWS.index(window)]["values"][j])))
                    for j, other in enumerate(WINDOWS)
                    if other != window and probability_corr[WINDOWS.index(window)]["values"][j] is not None
                ]) if pair_corr else None,
                "leave_one_out_brier_delta": contribution_delta,
                "leave_one_out_accuracy_delta": accuracy_delta,
                "contribution": "helps" if contribution_delta > 1e-6 else "hurts" if contribution_delta < -1e-6 else "neutral",
            })

    off_diagonal_signed = [
        float(row["values"][j])
        for i, row in enumerate(probability_corr)
        for j in range(len(WINDOWS))
        if i != j and row["values"][j] is not None
    ]
    off_diagonal_abs = [abs(value) for value in off_diagonal_signed]
    # Correlação positiva indica movimentos no mesmo sentido e possível
    # redundância. Correlação negativa pode representar diversidade; não deve
    # ser penalizada como se fosse duplicação de sinal.
    off_diagonal_positive = [max(0.0, value) for value in off_diagonal_signed]
    average_abs_corr = _mean(off_diagonal_abs) if off_diagonal_abs else None
    off_diagonal_negative = [abs(value) for value in off_diagonal_signed if value < 0.0]
    average_positive_corr = _mean(off_diagonal_positive) if off_diagonal_positive else None
    average_negative_corr = _mean(off_diagonal_negative) if off_diagonal_negative else 0.0 if off_diagonal_signed else None
    average_signed_corr = _mean(off_diagonal_signed) if off_diagonal_signed else None
    status_label = "insufficient_samples"
    interpretation = f"Aguardando {MIN_CORRELATION_SAMPLES} previsoes completas para estimar correlacoes estaveis."
    if sample_count >= MIN_CORRELATION_SAMPLES:
        if average_abs_corr is None:
            status_label = "low_probability_variation"
            interpretation = "As probabilidades variaram pouco; Pearson nao pode ser estimado com estabilidade."
        elif (average_positive_corr or 0.0) >= 0.75:
            status_label = "high_redundancy"
            interpretation = "Redundancia positiva elevada: as probabilidades das janelas tendem a mover-se no mesmo sentido."
        elif (average_positive_corr or 0.0) >= 0.40:
            status_label = "moderate_redundancy"
            interpretation = "Redundancia positiva moderada. Correlacoes negativas podem indicar previsoes complementares."
        else:
            status_label = "lower_redundancy"
            interpretation = "Pouca redundancia positiva media; correlacao baixa nao prova independencia nem vantagem preditiva."
    return {
        "sample_count": sample_count,
        "minimum_samples": MIN_CORRELATION_SAMPLES,
        "ready": sample_count >= MIN_CORRELATION_SAMPLES,
        "status": status_label,
        "interpretation": interpretation,
        "average_absolute_probability_correlation": average_abs_corr,
        "average_positive_probability_correlation": average_positive_corr,
        "average_negative_probability_correlation": average_negative_corr,
        "average_signed_probability_correlation": average_signed_corr,
        "probability_correlation": probability_corr,
        "signal_agreement": signal_agreement,
        "error_correlation": error_corr,
        "co_error_rate": co_error,
        "modules": module_metrics,
    }


def _feature_vector(history: list[int], expected_window: int) -> list[float]:
    """Extrai 19 caracteristicas especializadas para o horizonte solicitado."""
    if len(history) < expected_window:
        raise ValueError("Historico insuficiente para esta janela.")
    if expected_window not in WINDOW_PROFILES:
        raise ValueError("Perfil de janela neural desconhecido.")
    data = history[-expected_window:]
    if any(not isinstance(d, int) or isinstance(d, bool) or not 0 <= d <= 9 for d in data):
        raise ArithmeticError("Historico contem digito invalido.")

    parity = [1.0 if d % 2 == 0 else -1.0 for d in data]
    n = len(data)
    short_scale, medium_scale, long_scale = WINDOW_PROFILES[expected_window]["scales"]

    def parity_mean(length: int) -> float:
        return _mean(parity[-min(n, length):])

    def transition_rate(length: int) -> float:
        sample = parity[-min(n, length):]
        return sum(1 for i in range(1, len(sample)) if sample[i] != sample[i - 1]) / max(1, len(sample) - 1)

    lag_values = [parity[-k] if n >= k else 0.0 for k in (1, 2, 3)]

    run = 1
    while run < n and parity[-run - 1] == parity[-1]:
        run += 1
    run_signed = (run / max(1, min(n, short_scale))) * parity[-1]
    run_signed = max(-1.0, min(1.0, run_signed))

    longest = 1
    current = 1
    for i in range(1, n):
        if parity[i] == parity[i - 1]:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    longest_run = min(1.0, longest / max(1, min(n, long_scale)))

    digits = [float(d) for d in data]
    d_mean = _mean(digits)
    d_std = _std(digits, d_mean)
    deltas = [abs(digits[i] - digits[i - 1]) / 9.0 for i in range(1, n)]

    counts = [0] * 10
    for digit in data:
        counts[digit] += 1
    probabilities = [c / n for c in counts if c]
    entropy = -math.fsum(p * math.log(p) for p in probabilities) / math.log(10.0)

    quarter = max(1, n // 4)
    older = parity[:quarter]
    newer = parity[-quarter:]
    drift = _mean(newer) - _mean(older)
    blocks = [parity[i:min(n, i + quarter)] for i in range(0, n, quarter)]
    block_means = [_mean(block) for block in blocks if block]
    block_dispersion = _std(block_means, _mean(block_means)) if block_means else 0.0
    centered_left = parity[:-1]
    centered_right = parity[1:]
    auto_corr = _pearson(centered_left, centered_right)
    if auto_corr is None:
        auto_corr = 0.0

    features = [
        1.0,
        max(-1.0, min(1.0, parity_mean(short_scale))),
        max(-1.0, min(1.0, parity_mean(medium_scale))),
        max(-1.0, min(1.0, parity_mean(long_scale))),
        max(0.0, min(1.0, transition_rate(short_scale))),
        max(0.0, min(1.0, transition_rate(medium_scale))),
        max(0.0, min(1.0, transition_rate(long_scale))),
        *lag_values,
        run_signed,
        longest_run,
        max(-1.0, min(1.0, drift / 2.0)),
        max(0.0, min(1.0, block_dispersion)),
        max(-1.0, min(1.0, (d_mean - 4.5) / 4.5)),
        max(0.0, min(1.0, d_std / 4.5)),
        max(0.0, min(1.0, entropy)),
        max(0.0, min(1.0, _mean(deltas[-min(len(deltas), long_scale):]) if deltas else 0.0)),
        max(-1.0, min(1.0, auto_corr)),
    ]
    selected = set(WINDOW_PROFILES[expected_window]["features"])
    features = [value if index in selected else 0.0 for index, value in enumerate(features)]
    if len(features) != FEATURE_COUNT or not all(math.isfinite(v) for v in features):
        raise ArithmeticError("Vetor de caracteristicas falhou na validacao matematica.")
    return features


class OnlineMLP:
    """MLP pequena (19 entradas mascaradas por perfil, 8 neuronios, 1 saida).

    Treinamento online prequential: a predicao e criada antes do tick seguinte;
    somente quando o resultado real chega e que os pesos sao atualizados.
    """

    def __init__(self, window: int, seed_text: str) -> None:
        self.window = window
        self.profile = WINDOW_PROFILES[window]
        seed = int.from_bytes(hashlib.sha256(seed_text.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        self.w1 = [[rng.uniform(-0.035, 0.035) for _ in range(FEATURE_COUNT)] for _ in range(HIDDEN_UNITS)]
        self.b1 = [0.0 for _ in range(HIDDEN_UNITS)]
        self.w2 = [rng.uniform(-0.035, 0.035) for _ in range(HIDDEN_UNITS)]
        self.b2 = 0.0
        self.vw1 = [[0.0 for _ in range(FEATURE_COUNT)] for _ in range(HIDDEN_UNITS)]
        self.vb1 = [0.0 for _ in range(HIDDEN_UNITS)]
        self.vw2 = [0.0 for _ in range(HIDDEN_UNITS)]
        self.vb2 = 0.0
        self.n = 0
        self.correct = 0
        self.rolling: deque[dict[str, float]] = deque(maxlen=ROLLING_SIZE)
        self.pending: dict[str, Any] | None = None

    def _validate_parameters(self) -> None:
        if len(self.w1) != HIDDEN_UNITS or any(len(row) != FEATURE_COUNT for row in self.w1):
            raise ArithmeticError("Dimensoes invalidas na matriz de pesos da rede.")
        if len(self.vw1) != HIDDEN_UNITS or any(len(row) != FEATURE_COUNT for row in self.vw1):
            raise ArithmeticError("Dimensoes invalidas na matriz de momentum da rede.")
        if (
            len(self.b1) != HIDDEN_UNITS
            or len(self.w2) != HIDDEN_UNITS
            or len(self.vb1) != HIDDEN_UNITS
            or len(self.vw2) != HIDDEN_UNITS
        ):
            raise ArithmeticError("Dimensoes invalidas nos vetores da rede.")
        numeric_groups: list[Any] = [self.b1, self.w2, self.vb1, self.vw2]
        for group in numeric_groups:
            if not all(_is_finite_number(v) for v in group):
                raise ArithmeticError("Peso ou momento nao finito.")
        if not _is_finite_number(self.b2) or not _is_finite_number(self.vb2):
            raise ArithmeticError("Bias nao finito.")
        for group in (self.w1, self.vw1):
            for row in group:
                if not all(_is_finite_number(v) for v in row):
                    raise ArithmeticError("Matriz contem valor nao finito.")
        if any(abs(v) > 5.0 for row in self.w1 for v in row) or any(abs(v) > 5.0 for v in self.w2):
            raise ArithmeticError("Peso neural excedeu o limite de seguranca.")

    def forward(self, features: list[float]) -> tuple[float, list[float]]:
        self._validate_parameters()
        if len(features) != FEATURE_COUNT or not all(_is_finite_number(v) for v in features):
            raise ArithmeticError("Entrada da rede neural invalida.")
        hidden: list[float] = []
        for i in range(HIDDEN_UNITS):
            z = self.b1[i] + math.fsum(self.w1[i][j] * features[j] for j in range(FEATURE_COUNT))
            hidden.append(math.tanh(max(-12.0, min(12.0, z))))
        z_out = self.b2 + math.fsum(self.w2[i] * hidden[i] for i in range(HIDDEN_UNITS))
        probability = _sigmoid(z_out)
        if not 0.0 <= probability <= 1.0 or not math.isfinite(probability):
            raise ArithmeticError("Probabilidade de saida fora do intervalo permitido.")
        return probability, hidden

    def train(self, features: list[float], target: int) -> None:
        if target not in (0, 1):
            raise ArithmeticError("Rotulo de treinamento precisa ser 0 ou 1.")
        probability, hidden = self.forward(features)
        error = probability - float(target)

        grad_b2 = error
        grad_w2 = [error * h for h in hidden]
        grad_b1: list[float] = []
        grad_w1: list[list[float]] = []
        for i in range(HIDDEN_UNITS):
            delta_hidden = error * self.w2[i] * (1.0 - hidden[i] * hidden[i])
            grad_b1.append(delta_hidden)
            grad_w1.append([delta_hidden * x for x in features])

        # Gradient clipping global: impede atualizacoes abruptas.
        grad_values = [grad_b2, *grad_w2, *grad_b1]
        for row in grad_w1:
            grad_values.extend(row)
        norm = math.sqrt(math.fsum(g * g for g in grad_values))
        if not math.isfinite(norm):
            raise ArithmeticError("Gradiente nao finito.")
        clip_scale = min(1.0, 2.0 / max(norm, 1e-12))
        lr = float(self.profile["lr"])
        momentum = float(self.profile["momentum"])
        l2 = float(self.profile["l2"])

        # Momentum SGD com regularizacao L2 e limites defensivos.
        self.vb2 = momentum * self.vb2 + clip_scale * grad_b2
        self.b2 = max(-5.0, min(5.0, self.b2 - lr * self.vb2))
        for i in range(HIDDEN_UNITS):
            g2 = clip_scale * grad_w2[i] + l2 * self.w2[i]
            self.vw2[i] = momentum * self.vw2[i] + g2
            self.w2[i] = max(-5.0, min(5.0, self.w2[i] - lr * self.vw2[i]))

            gb1 = clip_scale * grad_b1[i]
            self.vb1[i] = momentum * self.vb1[i] + gb1
            self.b1[i] = max(-5.0, min(5.0, self.b1[i] - lr * self.vb1[i]))
            for j in range(FEATURE_COUNT):
                gw = clip_scale * grad_w1[i][j] + l2 * self.w1[i][j]
                self.vw1[i][j] = momentum * self.vw1[i][j] + gw
                self.w1[i][j] = max(-5.0, min(5.0, self.w1[i][j] - lr * self.vw1[i][j]))

        self._validate_parameters()

    def record(self, p_even: float, target: int) -> None:
        hit = int((p_even >= 0.5) == (target == 1))
        brier = (p_even - float(target)) ** 2
        if not math.isfinite(brier):
            raise ArithmeticError("Brier Score nao finito.")
        self.n += 1
        self.correct += hit
        self.rolling.append({"hit": float(hit), "brier": float(brier)})

    def recent_metrics(self) -> dict[str, float | int | None]:
        values = list(self.rolling)
        if not values:
            return {"accuracy": None, "brier": None, "recent_n": 0}
        return {
            "accuracy": _mean([v["hit"] for v in values]),
            "brier": _mean([v["brier"] for v in values]),
            "recent_n": len(values),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "architecture_version": ARCHITECTURE_VERSION,
            "feature_count": FEATURE_COUNT,
            "w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2,
            "vw1": self.vw1, "vb1": self.vb1, "vw2": self.vw2, "vb2": self.vb2,
            "n": self.n, "correct": self.correct,
            "rolling": list(self.rolling), "pending": self.pending,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        # Validacao integral antes de aceitar um estado carregado do disco.
        if (
            int(data.get("feature_count", 0)) != FEATURE_COUNT
            or int(data.get("architecture_version", 0)) != ARCHITECTURE_VERSION
        ):
            raise ArithmeticError("Arquitetura ou dimensao de caracteristicas mudou; modelo precisa migrar.")
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        self.vw1 = data.get("vw1", [[0.0] * FEATURE_COUNT for _ in range(HIDDEN_UNITS)])
        self.vb1 = data.get("vb1", [0.0] * HIDDEN_UNITS)
        self.vw2 = data.get("vw2", [0.0] * HIDDEN_UNITS)
        self.vb2 = float(data.get("vb2", 0.0))
        self.n = max(0, int(data.get("n", 0)))
        self.correct = max(0, int(data.get("correct", 0)))
        self.rolling = deque(maxlen=ROLLING_SIZE)
        for row in data.get("rolling", [])[-ROLLING_SIZE:]:
            hit = float(row["hit"])
            brier = float(row["brier"])
            if not (math.isfinite(hit) and hit in (0.0, 1.0) and math.isfinite(brier) and 0 <= brier <= 1):
                raise ArithmeticError("Metricas persistidas invalidas.")
            self.rolling.append({"hit": hit, "brier": brier})
        self.pending = data.get("pending")
        self._validate_parameters()


class NeuralSession:
    def __init__(self, client_id: str, symbol: str) -> None:
        self.client_id = client_id
        self.symbol = symbol
        self.history: deque[int] = deque(maxlen=1000)
        self.models = {
            window: OnlineMLP(window, f"{client_id}:{symbol}:{window}:v3-specialized")
            for window in WINDOWS
        }
        self.last_seq = 0
        self.ensemble_n = 0
        self.ensemble_correct = 0
        self.ensemble_rolling: deque[dict[str, Any]] = deque(maxlen=ROLLING_SIZE)
        self._correlation_cache: dict[str, Any] = _matrix_report([])
        self._correlation_dirty = True
        self._correlation_last_refresh_n = -1
        self.ensemble_pending: dict[str, Any] | None = None
        self.tick_gaps = 0
        self.math_errors = 0
        self.last_response: dict[str, Any] | None = None
        self.require_brier_improvement = True
        self.brier_policy_initialized = False
        self.resync_count = 0
        self.legacy_model_metrics: dict[str, Any] = {}
        self.legacy_ensemble_metrics: dict[str, Any] = {}
        self.architecture_migrated = False
        self.updated_at = time.time()

    def seed(self, digits: list[int]) -> dict[str, Any]:
        """Atualiza o contexto de mercado sem apagar pesos, métricas ou previsões salvas.

        Uma previsão que ficou pendente enquanto o navegador estava desconectado é
        marcada como interrompida pelo Registry antes de limpar o estado pendente.
        """
        had_previous_state = bool(self.ensemble_n or any(m.n for m in self.models.values()) or self.last_response)
        interrupted_forecast_id = None
        if self.ensemble_pending:
            interrupted_forecast_id = self.ensemble_pending.get("forecast_id")
        self.history.clear()
        self.history.extend(digits[-MAX_TICKS_PER_SEED:])
        for model in self.models.values():
            model.pending = None
        self.ensemble_pending = None
        # A sequência do fluxo do navegador começa novamente em 1 após o seed.
        self.last_seq = 0
        # O novo histórico completo restabelece uma fronteira sincronizada.
        self.tick_gaps = 0
        self.resync_count += 1
        self.updated_at = time.time()
        return {
            "resumed": had_previous_state,
            "interrupted_forecast_id": interrupted_forecast_id,
        }

    def _module_predictions(self) -> list[dict[str, Any]]:
        history = list(self.history)
        outputs: list[dict[str, Any]] = []
        for window in WINDOWS:
            model = self.models[window]
            if len(history) < window:
                outputs.append({
                    "window": window, "ready": False, "p_even": 0.5,
                    "p_odd": 0.5, "vote": "NEUTRAL", "samples": model.n,
                    "accuracy": None, "brier": None, "ensemble_weight": 0.0,
                    "specialization": WINDOW_PROFILES[window]["name"],
                    "feature_scales": list(WINDOW_PROFILES[window]["scales"]),
                    "legacy_metrics": self.legacy_model_metrics.get(str(window)),
                })
                model.pending = None
                continue

            features = _feature_vector(history, window)
            raw_probability, _ = model.forward(features)
            # Shrinkage: reduz probabilidades extremas ate haver feedback suficiente.
            shrink = min(1.0, model.n / float(MIN_EVALUATIONS))
            p_even = 0.5 + (raw_probability - 0.5) * shrink
            if not math.isfinite(p_even) or not 0.0 <= p_even <= 1.0:
                raise ArithmeticError("Probabilidade da janela invalida.")
            model.pending = {"features": features, "p_even": p_even}
            vote = "EVEN" if p_even > 0.5 else "ODD" if p_even < 0.5 else "NEUTRAL"
            metrics = model.recent_metrics()
            outputs.append({
                "window": window,
                "ready": True,
                "p_even": p_even,
                "p_odd": 1.0 - p_even,
                "vote": vote,
                "samples": model.n,
                "recent_n": metrics["recent_n"],
                # Campo padrao e sempre a metrica movel recente; acumulado fica separado.
                "accuracy": metrics["accuracy"],
                "brier": metrics["brier"],
                "recent_accuracy": metrics["accuracy"],
                "recent_brier": metrics["brier"],
                "lifetime_accuracy": (model.correct / model.n) if model.n else None,
                "ensemble_weight": 0.0,
                "specialization": WINDOW_PROFILES[window]["name"],
                "feature_scales": list(WINDOW_PROFILES[window]["scales"]),
                "legacy_metrics": self.legacy_model_metrics.get(str(window)),
            })
        return outputs

    def _ensemble_weights(self, active: list[dict[str, Any]]) -> list[float]:
        if not active:
            return []
        # O peso combina skill individual, contribuicao leave-one-out e redundancia.
        # Um modulo parecido com outro de melhor desempenho perde parte do peso.
        report = self.correlation_report()
        contributions = {int(x["window"]): x for x in report.get("modules", [])}
        corr_rows = {int(x["window"]): x["values"] for x in report.get("probability_correlation", [])}
        skill_by_window: dict[int, float] = {}
        for item in active:
            brier = item.get("brier")
            recent_n = int(item.get("recent_n", 0))
            if brier is None or recent_n < 30:
                skill_by_window[int(item["window"])] = 0.0
            else:
                skill_by_window[int(item["window"])] = max(-2.0, min(2.0, (0.25 - float(brier)) * 12.0))
        scores: list[float] = []
        for item in active:
            window = int(item["window"])
            score = skill_by_window[window]
            contribution = contributions.get(window)
            if contribution and int(contribution.get("samples", 0)) >= MIN_CORRELATION_SAMPLES:
                delta = float(contribution.get("leave_one_out_brier_delta") or 0.0)
                score += max(-0.75, min(0.75, delta * 30.0))

            values = corr_rows.get(window, [])
            redundancy_penalty = 0.0
            comparisons = 0
            for other in active:
                other_window = int(other["window"])
                if other_window == window:
                    continue
                try:
                    corr = values[WINDOWS.index(other_window)]
                except (IndexError, ValueError, TypeError):
                    corr = None
                if corr is None:
                    continue
                stronger_gap = max(0.0, skill_by_window[other_window] - skill_by_window[window])
                redundancy_penalty += max(0.0, float(corr)) * stronger_gap
                comparisons += 1
            if comparisons:
                score -= min(0.6, (redundancy_penalty / comparisons) * 0.20)
            scores.append(max(-3.0, min(3.0, score)))
        max_score = max(scores)
        raw = [math.exp(score - max_score) for score in scores]
        total = math.fsum(raw)
        if not math.isfinite(total) or total <= 0:
            raise ArithmeticError("Normalizacao dos pesos do ensemble falhou.")
        weights = [value / total for value in raw]
        # Piso pequeno impede o colapso total de um módulo por amostra curta.
        weights = [max(0.01, value) for value in weights]
        total = math.fsum(weights)
        return [value / total for value in weights]

    def _predict_ensemble(self, modules: list[dict[str, Any]]) -> dict[str, Any]:
        active = [item for item in modules if item["ready"]]
        if not active:
            return {
                "p_even": 0.5, "p_odd": 0.5, "confidence": 0.5,
                "active_windows": 0, "full_ensemble": False,
                "weights": {}, "decision": "WAIT",
                "votes_even": 0, "votes_odd": 0, "votes_neutral": 0,
                "votes_required": MAJORITY_VOTES_REQUIRED,
                "vote_agreement": 0.0, "decision_probability": None,
            }

        report = self.correlation_report()
        weights = self._ensemble_weights(active)
        for item, weight in zip(active, weights):
            item["ensemble_weight"] = weight

        # A probabilidade ponderada continua disponivel para calibracao e analise.
        # A DIRECAO do sinal, porem, vem de votos iguais das seis redes: uma rede,
        # um voto. Assim, uma rede com peso alto nao consegue dominar a decisao.
        p_even = math.fsum(item["p_even"] * weight for item, weight in zip(active, weights))
        if not math.isfinite(p_even) or not 0.0 <= p_even <= 1.0:
            raise ArithmeticError("Saida agregada do ensemble invalida.")
        p_odd = 1.0 - p_even
        if abs((p_even + p_odd) - 1.0) > 1e-12:
            raise ArithmeticError("A soma das probabilidades nao e igual a 1.")

        votes_even = sum(1 for item in active if item.get("vote") == "EVEN")
        votes_odd = sum(1 for item in active if item.get("vote") == "ODD")
        votes_neutral = sum(1 for item in active if item.get("vote") not in ("EVEN", "ODD"))
        if votes_even >= MAJORITY_VOTES_REQUIRED:
            decision = "EVEN"
            selected_votes = votes_even
            decision_probability = p_even
        elif votes_odd >= MAJORITY_VOTES_REQUIRED:
            decision = "ODD"
            selected_votes = votes_odd
            decision_probability = p_odd
        else:
            decision = "WAIT"
            selected_votes = max(votes_even, votes_odd)
            decision_probability = None

        return {
            "p_even": p_even,
            "p_odd": p_odd,
            "confidence": max(p_even, p_odd),
            "decision": decision,
            "votes_even": votes_even,
            "votes_odd": votes_odd,
            "votes_neutral": votes_neutral,
            "votes_required": MAJORITY_VOTES_REQUIRED,
            "vote_agreement": selected_votes / len(active) if active else 0.0,
            "decision_probability": decision_probability,
            "active_windows": len(active),
            "full_ensemble": len(active) == len(WINDOWS),
            "weights": {str(item["window"]): weight for item, weight in zip(active, weights)},
            "correlation_adjustment": bool(report.get("sample_count", 0) >= MIN_CORRELATION_SAMPLES),
        }

    def correlation_report(self) -> dict[str, Any]:
        # A matriz é diagnóstica e também ajusta parcialmente os pesos do ensemble.
        # Recalculá-la em todo tick adiciona trabalho desnecessário ao caminho da ordem.
        # O cache é renovado a cada 10 resultados avaliados, mantendo a tendência atual.
        refresh_due = (
            self._correlation_last_refresh_n < 0
            or self.ensemble_n - self._correlation_last_refresh_n >= CORRELATION_REFRESH_EVERY
        )
        if self._correlation_dirty and refresh_due:
            self._correlation_cache = _matrix_report(list(self.ensemble_rolling)[-ROLLING_SIZE:])
            self._correlation_last_refresh_n = self.ensemble_n
            self._correlation_dirty = False
        return self._correlation_cache

    def _record_previous_outcome(self, digit: int) -> dict[str, Any] | None:
        target = 1 if digit % 2 == 0 else 0
        resolved_forecast: dict[str, Any] | None = None
        for model in self.models.values():
            pending = model.pending
            if not pending:
                continue
            features = pending.get("features")
            p_even = float(pending.get("p_even"))
            if not isinstance(features, list) or len(features) != FEATURE_COUNT:
                raise ArithmeticError("Previsao pendente possui dimensao invalida.")
            if not all(_is_finite_number(v) for v in features) or not _is_finite_number(p_even):
                raise ArithmeticError("Previsao pendente contem valor nao finito.")
            model.record(p_even, target)
            model.train(features, target)
            model.pending = None

        if self.ensemble_pending:
            p_even = float(self.ensemble_pending["p_even"])
            predicted_side = str(self.ensemble_pending.get("prediction", ""))
            actual_side = "EVEN" if target == 1 else "ODD"
            # Compatibilidade para a unica previsao que eventualmente ficou
            # pendente antes da atualizacao, quando ainda nao havia voto salvo.
            if predicted_side in ("EVEN", "ODD", "WAIT"):
                hit = int(predicted_side == actual_side)
            else:
                hit = int((p_even >= 0.5) == (target == 1))
            brier = (p_even - target) ** 2
            if not (math.isfinite(p_even) and 0 <= p_even <= 1 and math.isfinite(brier)):
                raise ArithmeticError("Feedback do ensemble invalido.")
            self.ensemble_n += 1
            self.ensemble_correct += hit
            self.ensemble_rolling.append({
                "hit": float(hit),
                "brier": float(brier),
                "p_even": p_even,
                "modules": list(self.ensemble_pending.get("modules", [])),
                "actual_parity": "EVEN" if target == 1 else "ODD",
                "actual_digit": int(digit),
            })
            self._correlation_dirty = True
            resolved_forecast = {
                **self.ensemble_pending,
                "actual_digit": int(digit),
                "actual_parity": "EVEN" if target == 1 else "ODD",
                "hit": bool(hit),
                "brier": float(brier),
                "resolved_at": time.time(),
                "status": "EVALUATED",
            }
            self.ensemble_pending = None
        return resolved_forecast

    def process_tick(self, seq: int, digit: int) -> dict[str, Any]:
        if not 0 <= digit <= 9:
            raise ValueError("O digito precisa estar entre 0 e 9.")
        if seq <= self.last_seq:
            if seq == self.last_seq and self.last_response is not None:
                duplicate = dict(self.last_response)
                duplicate["duplicate"] = True
                return duplicate
            raise ValueError("Tick fora de ordem. Reenvie o historico para sincronizar o modelo.")
        if self.last_seq and seq != self.last_seq + 1:
            self.tick_gaps += abs(seq - self.last_seq - 1)
            # Sem ticks intermediarios, a sequencia de treino perde integridade.
            for model in self.models.values():
                model.pending = None
            self.ensemble_pending = None

        try:
            resolved_forecast = self._record_previous_outcome(digit)
            self.history.append(digit)
            modules = self._module_predictions()
            ensemble = self._predict_ensemble(modules)
            now = time.time()
            new_forecast: dict[str, Any] | None = None
            if ensemble["active_windows"]:
                forecast_id = uuid.uuid4().hex
                module_snapshot = [
                    {
                        "window": int(item["window"]),
                        "p_even": float(item["p_even"]),
                        "p_odd": float(item["p_odd"]),
                        "vote": str(item.get("vote", "NEUTRAL")),
                        "ensemble_weight": float(item.get("ensemble_weight", 0.0)),
                        "specialization": str(item.get("specialization", WINDOW_PROFILES[int(item["window"])]["name"])),
                        "feature_scales": list(item.get("feature_scales", WINDOW_PROFILES[int(item["window"])]["scales"])),
                    }
                    for item in modules if item["ready"]
                ]
                new_forecast = {
                    "forecast_id": forecast_id,
                    "seq": int(seq),
                    "created_at": now,
                    "p_even": float(ensemble["p_even"]),
                    "p_odd": float(ensemble["p_odd"]),
                    "prediction": str(ensemble["decision"]),
                    "decision": str(ensemble["decision"]),
                    "votes_even": int(ensemble["votes_even"]),
                    "votes_odd": int(ensemble["votes_odd"]),
                    "votes_neutral": int(ensemble["votes_neutral"]),
                    "votes_required": int(ensemble["votes_required"]),
                    "modules": module_snapshot,
                    "status": "PENDING",
                    "actual_digit": None,
                    "actual_parity": None,
                    "hit": None,
                    "brier": None,
                    "resolved_at": None,
                }
                self.ensemble_pending = {
                    "forecast_id": forecast_id,
                    "seq": int(seq),
                    "p_even": float(ensemble["p_even"]),
                    "prediction": str(ensemble["decision"]),
                    "modules": module_snapshot,
                }
            else:
                self.ensemble_pending = None
            self.last_seq = seq
            self.updated_at = time.time()
            rolling = list(self.ensemble_rolling)
            recent_accuracy = _mean([x["hit"] for x in rolling]) if rolling else None
            recent_brier = _mean([x["brier"] for x in rolling]) if rolling else None
            all_models_ready = all(self.models[w].n >= MIN_EVALUATIONS for w in WINDOWS)
            confidence = float(ensemble["confidence"])
            math_ok = self._math_guard(modules, ensemble)
            # Filtro conservador: amostra minima, as seis janelas ativas,
            # sem lacunas e resultado fora da amostra melhor que a referencia 50/50.
            brier_pass = (
                not self.require_brier_improvement
                or (recent_brier is not None and recent_brier < 0.25)
            )
            eligible = bool(
                math_ok
                and self.tick_gaps == 0
                and ensemble["full_ensemble"]
                and all_models_ready
                and self.ensemble_n >= MIN_EVALUATIONS
                and ensemble["decision"] in ("EVEN", "ODD")
                and max(ensemble["votes_even"], ensemble["votes_odd"]) >= MAJORITY_VOTES_REQUIRED
                and brier_pass
            )
            response = {
                "ok": True,
                "symbol": self.symbol,
                "seq": seq,
                "digit": digit,
                "parity": "EVEN" if digit % 2 == 0 else "ODD",
                "history_size": len(self.history),
                "forecast_count": self.ensemble_n,
                "accuracy": (self.ensemble_correct / self.ensemble_n) if self.ensemble_n else None,
                "recent_accuracy": recent_accuracy,
                "recent_brier": recent_brier,
                "recent_brier_n": len(rolling),
                "brier_reference": 0.25,
                "brier_delta": (recent_brier - 0.25) if recent_brier is not None else None,
                "require_brier_improvement": self.require_brier_improvement,
                "brier_filter_passed": brier_pass,
                "modules": modules,
                "ensemble": ensemble,
                "correlation": self.correlation_report(),
                "architecture_version": ARCHITECTURE_VERSION,
                "architecture_migrated": self.architecture_migrated,
                "legacy_ensemble_metrics": self.legacy_ensemble_metrics,
                "math_guard": {
                    "ok": math_ok,
                    "finite_values": True,
                    "dimensions": True,
                    "probability_range": True,
                    "probabilities_sum_to_one": True,
                    "gradient_clipping": True,
                    "tick_gaps": self.tick_gaps,
                    "errors": self.math_errors,
                },
                "ready_for_review": bool(
                    self.ensemble_n >= MIN_EVALUATIONS and ensemble["full_ensemble"] and math_ok
                ),
                "eligible_for_demo_trade": eligible,
                "trade_block_reason": _trade_block_reason(
                    math_ok=math_ok,
                    tick_gaps=self.tick_gaps,
                    full_ensemble=bool(ensemble["full_ensemble"]),
                    all_models_ready=all_models_ready,
                    ensemble_n=self.ensemble_n,
                    recent_brier=recent_brier,
                    decision=str(ensemble["decision"]),
                    votes_even=int(ensemble["votes_even"]),
                    votes_odd=int(ensemble["votes_odd"]),
                    votes_required=int(ensemble["votes_required"]),
                    require_brier_improvement=self.require_brier_improvement,
                ),
                "new_forecast": new_forecast,
                "resolved_forecast": resolved_forecast,
                "duplicate": False,
            }
            self.last_response = response
            return response
        except (ArithmeticError, OverflowError, ValueError):
            self.math_errors += 1
            # Falha matematica sempre bloqueia recomendacao; nao tenta inventar sinal.
            self.ensemble_pending = None
            for model in self.models.values():
                model.pending = None
            raise

    def _math_guard(self, modules: list[dict[str, Any]], ensemble: dict[str, Any]) -> bool:
        try:
            if not all(_is_finite_number(ensemble.get(k)) for k in ("p_even", "p_odd", "confidence")):
                return False
            if not (0.0 <= ensemble["p_even"] <= 1.0 and 0.0 <= ensemble["p_odd"] <= 1.0):
                return False
            if abs(ensemble["p_even"] + ensemble["p_odd"] - 1.0) > 1e-12:
                return False
            for item in modules:
                if item["ready"]:
                    if not all(_is_finite_number(item.get(k)) for k in ("p_even", "p_odd", "ensemble_weight")):
                        return False
                    if abs(item["p_even"] + item["p_odd"] - 1.0) > 1e-12:
                        return False
            vote_values = [ensemble.get(k) for k in ("votes_even", "votes_odd", "votes_neutral", "votes_required")]
            if any(not isinstance(value, int) or value < 0 for value in vote_values):
                return False
            if sum(vote_values[:3]) != int(ensemble.get("active_windows", 0)):
                return False
            if ensemble.get("decision") not in ("EVEN", "ODD", "WAIT"):
                return False
            if ensemble["decision"] == "EVEN" and ensemble["votes_even"] < MAJORITY_VOTES_REQUIRED:
                return False
            if ensemble["decision"] == "ODD" and ensemble["votes_odd"] < MAJORITY_VOTES_REQUIRED:
                return False
            for model in self.models.values():
                model._validate_parameters()
            return True
        except Exception:
            return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "symbol": self.symbol,
            "history": list(self.history),
            "models": {str(w): self.models[w].to_dict() for w in WINDOWS},
            "last_seq": self.last_seq,
            "ensemble_n": self.ensemble_n,
            "ensemble_correct": self.ensemble_correct,
            "ensemble_rolling": list(self.ensemble_rolling),
            "ensemble_pending": self.ensemble_pending,
            "tick_gaps": self.tick_gaps,
            "math_errors": self.math_errors,
            "require_brier_improvement": self.require_brier_improvement,
            "brier_policy_initialized": self.brier_policy_initialized,
            "resync_count": self.resync_count,
            "architecture_version": ARCHITECTURE_VERSION,
            "legacy_model_metrics": self.legacy_model_metrics,
            "legacy_ensemble_metrics": self.legacy_ensemble_metrics,
            "architecture_migrated": self.architecture_migrated,
            "last_response": self.last_response,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> "NeuralSession":
        session = cls(str(data["client_id"]), str(data["symbol"]))
        history = data.get("history", [])
        if not isinstance(history, list) or any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x <= 9 for x in history):
            raise ArithmeticError("Historico persistido invalido.")
        session.history.extend(history[-MAX_TICKS_PER_SEED:])

        saved_models = data.get("models", {})
        compatible = int(data.get("architecture_version", 0)) == ARCHITECTURE_VERSION
        for window in WINDOWS:
            saved = saved_models.get(str(window)) if isinstance(saved_models, dict) else None
            matrix = saved.get("w1") if isinstance(saved, dict) else None
            if (
                not isinstance(saved, dict)
                or int(saved.get("feature_count", 0)) != FEATURE_COUNT
                or int(saved.get("architecture_version", 0)) != ARCHITECTURE_VERSION
                or not isinstance(matrix, list)
                or len(matrix) != HIDDEN_UNITS
                or any(not isinstance(row, list) or len(row) != FEATURE_COUNT for row in matrix)
            ):
                compatible = False
                break

        if compatible:
            for window in WINDOWS:
                session.models[window].load_dict(saved_models[str(window)])
            session.legacy_model_metrics = data.get("legacy_model_metrics", {}) if isinstance(data.get("legacy_model_metrics", {}), dict) else {}
            session.legacy_ensemble_metrics = data.get("legacy_ensemble_metrics", {}) if isinstance(data.get("legacy_ensemble_metrics", {}), dict) else {}
            session.architecture_migrated = False
        else:
            # Migra o modelo antigo 14-8-1 para a arquitetura especializada 19-8-1.
            # O resumo anterior é preservado, mas não é misturado com métricas da nova
            # representação de características nem usado para treinar os novos pesos.
            legacy: dict[str, Any] = {}
            for window in WINDOWS:
                saved = saved_models.get(str(window), {}) if isinstance(saved_models, dict) else {}
                if not isinstance(saved, dict):
                    saved = {}
                rolling = saved.get("rolling", []) if isinstance(saved.get("rolling", []), list) else []
                valid_rows = [
                    row for row in rolling
                    if isinstance(row, dict)
                    and _is_finite_number(row.get("hit"))
                    and _is_finite_number(row.get("brier"))
                ]
                old_n = max(0, int(saved.get("n", 0) or 0))
                legacy[str(window)] = {
                    "samples": old_n,
                    "lifetime_accuracy": (
                        max(0, int(saved.get("correct", 0) or 0)) / old_n if old_n else None
                    ),
                    "recent_accuracy": _mean([float(row["hit"]) for row in valid_rows]) if valid_rows else None,
                    "recent_brier": _mean([float(row["brier"]) for row in valid_rows]) if valid_rows else None,
                    "recent_n": len(valid_rows),
                }
            stored_legacy_models = data.get("legacy_model_metrics")
            session.legacy_model_metrics = (
                stored_legacy_models if isinstance(stored_legacy_models, dict) and stored_legacy_models
                else legacy
            )
            previous_n = max(0, int(data.get("ensemble_n", 0) or 0))
            previous_correct = max(0, int(data.get("ensemble_correct", 0) or 0))
            previous_rolling = data.get("ensemble_rolling", []) if isinstance(data.get("ensemble_rolling", []), list) else []
            valid_ensemble_rows = [
                row for row in previous_rolling
                if isinstance(row, dict)
                and _is_finite_number(row.get("hit"))
                and _is_finite_number(row.get("brier"))
            ]
            stored_legacy_ensemble = data.get("legacy_ensemble_metrics")
            session.legacy_ensemble_metrics = (
                stored_legacy_ensemble
                if isinstance(stored_legacy_ensemble, dict) and stored_legacy_ensemble
                else {
                    "samples": previous_n,
                    "lifetime_accuracy": previous_correct / previous_n if previous_n else None,
                    "recent_accuracy": _mean([float(row["hit"]) for row in valid_ensemble_rows]) if valid_ensemble_rows else None,
                    "recent_brier": _mean([float(row["brier"]) for row in valid_ensemble_rows]) if valid_ensemble_rows else None,
                    "recent_n": len(valid_ensemble_rows),
                }
            )
            session.architecture_migrated = True

        session.last_seq = max(0, int(data.get("last_seq", 0)))
        session.ensemble_n = max(0, int(data.get("ensemble_n", 0))) if compatible else 0
        session.ensemble_correct = max(0, int(data.get("ensemble_correct", 0))) if compatible else 0
        session.ensemble_rolling = deque(maxlen=ROLLING_SIZE)
        rolling_source = data.get("ensemble_rolling", []) if compatible else []
        for row in rolling_source[-ROLLING_SIZE:]:
            hit = float(row["hit"])
            brier = float(row["brier"])
            if hit not in (0.0, 1.0) or not math.isfinite(brier) or not 0 <= brier <= 1:
                raise ArithmeticError("Metricas do ensemble persistidas invalidas.")
            restored: dict[str, Any] = {"hit": hit, "brier": brier}
            if row.get("p_even") is not None and _is_finite_number(row.get("p_even")):
                restored["p_even"] = float(row["p_even"])
            if isinstance(row.get("modules"), list):
                restored["modules"] = row["modules"]
            if row.get("actual_parity") in ("EVEN", "ODD"):
                restored["actual_parity"] = row["actual_parity"]
            session.ensemble_rolling.append(restored)

        # Não pontuar uma previsão pendente da arquitetura antiga com um novo tick.
        session.ensemble_pending = None if not compatible else data.get("ensemble_pending")
        session.tick_gaps = max(0, int(data.get("tick_gaps", 0)))
        session.math_errors = max(0, int(data.get("math_errors", 0)))
        session.require_brier_improvement = bool(data.get("require_brier_improvement", True))
        session.brier_policy_initialized = bool(data.get("brier_policy_initialized", False))
        session.resync_count = max(0, int(data.get("resync_count", 0)))
        session.last_response = None if not compatible else data.get("last_response")
        session.updated_at = float(data.get("updated_at", time.time()))
        return session


def _trade_block_reason(
    *, math_ok: bool, tick_gaps: int, full_ensemble: bool,
    all_models_ready: bool, ensemble_n: int,
    recent_brier: float | None, decision: str,
    votes_even: int, votes_odd: int, votes_required: int,
    require_brier_improvement: bool,
) -> str:
    if not math_ok:
        return "Validador matematico bloqueou o sinal."
    if tick_gaps:
        return "Existem ticks ausentes; sincronize novamente o historico."
    if not full_ensemble:
        return "A janela de 1000 ticks ainda nao esta preenchida."
    if not all_models_ready or ensemble_n < MIN_EVALUATIONS:
        return f"Aguardando pelo menos {MIN_EVALUATIONS} previsoes futuras avaliadas."
    if decision not in ("EVEN", "ODD"):
        return (
            f"Sem maioria: PAR {votes_even}/6 · IMPAR {votes_odd}/6. "
            f"Sao necessarios pelo menos {votes_required}/6 votos para comprar."
        )
    if require_brier_improvement and (recent_brier is None or recent_brier >= 0.25):
        return "Filtro Brier ativo: erro recente nao esta abaixo de 0,25000. Desative essa opcao para dispensar somente este filtro."
    side = "PAR" if decision == "EVEN" else "IMPAR"
    votes = votes_even if decision == "EVEN" else votes_odd
    return f"Maioria aprovada: {side} com {votes}/6 votos; verificar payout e risco no painel."


# =============================================================================
# Gerenciador de sessoes, persistencia e bloqueio matematico
# =============================================================================


class NeuralRegistry:
    def __init__(self) -> None:
        self.sessions: dict[tuple[str, str], NeuralSession] = {}
        self.lock = threading.RLock()
        self.ticks_since_save = 0
        self.state_path = STATE_FILE
        self.model_state_saved = False
        self.model_state_error: str | None = None
        self.db_path = PREDICTION_DB_FILE
        self.prediction_db_saved = False
        self.prediction_db_error: str | None = None
        self.db = self._open_prediction_db()
        self._load()

    def _open_prediction_db(self) -> sqlite3.Connection | None:
        candidates = [PREDICTION_DB_FILE, FALLBACK_PREDICTION_DB_FILE]
        for candidate in candidates:
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(str(candidate), timeout=15.0, check_same_thread=False)
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS forecasts (
                        forecast_id TEXT PRIMARY KEY,
                        client_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        seq INTEGER NOT NULL,
                        created_at REAL NOT NULL,
                        p_even REAL NOT NULL,
                        p_odd REAL NOT NULL,
                        prediction TEXT NOT NULL,
                        modules_json TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'PENDING',
                        actual_digit INTEGER,
                        actual_parity TEXT,
                        hit INTEGER,
                        brier REAL,
                        resolved_at REAL,
                        architecture_version INTEGER NOT NULL DEFAULT 2
                    )
                """)
                columns = {row[1] for row in connection.execute("PRAGMA table_info(forecasts)").fetchall()}
                if "architecture_version" not in columns:
                    connection.execute(
                        "ALTER TABLE forecasts ADD COLUMN architecture_version INTEGER NOT NULL DEFAULT 2"
                    )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_forecasts_client_symbol_time "
                    "ON forecasts(client_id, symbol, created_at DESC)"
                )
                connection.commit()
                self.db_path = candidate
                self.prediction_db_saved = True  # banco criado e pronto para registrar previsoes
                self.prediction_db_error = None
                return connection
            except Exception as exc:
                self.prediction_db_error = str(exc)[:240]
                try:
                    connection.close()  # type: ignore[possibly-undefined]
                except Exception:
                    pass
        return None

    def persistence_status(self) -> dict[str, Any]:
        # O caminho /var/data so e considerado duravel quando o Render Disk esta
        # realmente montado; criar uma pasta comum nesse caminho nao e suficiente.
        disk_mounted = os.path.ismount("/var/data")
        durable_path = str(self.state_path).startswith("/var/data") and str(self.db_path).startswith("/var/data")
        durable = bool(disk_mounted and durable_path and self.model_state_saved and self.prediction_db_saved)
        return {
            "model_state_saved": self.model_state_saved,
            "prediction_history_saved": self.prediction_db_saved,
            "durable_across_redeploys": durable,
            "needs_render_disk": not durable,
            "disk_mounted": disk_mounted,
            "state_path": str(self.state_path),
            "database_path": str(self.db_path),
            "message": (
                "Previsoes e estado neural salvos no Render Disk montado em /var/data."
                if durable else
                "Salvamento automatico ativo nesta instancia, mas sem confirmacao de Render Disk montado em /var/data; os dados podem ser perdidos em reinicializacoes/deploys."
            ),
        }

    def _load(self) -> None:
        candidates = [STATE_FILE, FALLBACK_STATE_FILE]
        raw: Any = None
        loaded_path: Path | None = None
        for candidate in candidates:
            try:
                if candidate.is_file():
                    raw = json.loads(candidate.read_text(encoding="utf-8"))
                    loaded_path = candidate
                    break
            except Exception:
                continue
        if not isinstance(raw, dict):
            return
        saved = raw.get("sessions", [])
        if isinstance(saved, list):
            for item in saved:
                try:
                    session = NeuralSession.from_state_dict(item)
                    self.sessions[(session.client_id, session.symbol)] = session
                    if session.architecture_migrated:
                        pending = item.get("ensemble_pending") if isinstance(item, dict) else None
                        pending_id = pending.get("forecast_id") if isinstance(pending, dict) else None
                        if pending_id:
                            self._write_prediction_events(
                                session.client_id, session.symbol, None, None, str(pending_id)
                            )
                        session.last_seq = 0
                        session.ensemble_pending = None
                except Exception:
                    continue
        if loaded_path:
            self.state_path = loaded_path
            self.model_state_saved = True
        if any(session.architecture_migrated for session in self.sessions.values()):
            self._save()
        if len(self.sessions) > MAX_CLIENTS * len(SYMBOLS):
            self.sessions = dict(list(self.sessions.items())[-MAX_CLIENTS * len(SYMBOLS):])

    def _save(self) -> bool:
        payload = {"version": 4, "sessions": [s.state_dict() for s in self.sessions.values()]}
        candidates = [STATE_FILE, FALLBACK_STATE_FILE]
        last_error: Exception | None = None
        for candidate in candidates:
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                temp = candidate.with_suffix(candidate.suffix + ".tmp")
                temp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
                temp.replace(candidate)
                self.state_path = candidate
                self.model_state_saved = True
                self.model_state_error = None
                return True
            except Exception as exc:
                last_error = exc
        self.model_state_saved = False
        self.model_state_error = str(last_error)[:240] if last_error else "Falha desconhecida ao salvar estado neural."
        return False

    def _write_prediction_events(
        self,
        client_id: str,
        symbol: str,
        resolved: dict[str, Any] | None,
        created: dict[str, Any] | None,
        interrupted_id: str | None = None,
    ) -> bool:
        if self.db is None:
            self.prediction_db_saved = False
            return False
        try:
            if interrupted_id:
                self.db.execute(
                    "UPDATE forecasts SET status='INTERRUPTED' WHERE forecast_id=? AND client_id=? AND symbol=? AND status='PENDING'",
                    (interrupted_id, client_id, symbol),
                )
            if resolved:
                self.db.execute(
                    """UPDATE forecasts SET status=?, actual_digit=?, actual_parity=?, hit=?, brier=?, resolved_at=?
                       WHERE forecast_id=? AND client_id=? AND symbol=?""",
                    (
                        str(resolved.get("status", "EVALUATED")),
                        int(resolved["actual_digit"]),
                        str(resolved["actual_parity"]),
                        1 if resolved.get("hit") else 0,
                        float(resolved["brier"]),
                        float(resolved["resolved_at"]),
                        str(resolved["forecast_id"]), client_id, symbol,
                    ),
                )
            if created:
                self.db.execute(
                    """INSERT OR IGNORE INTO forecasts
                       (forecast_id, client_id, symbol, seq, created_at, p_even, p_odd, prediction, modules_json, status, architecture_version)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)""",
                    (
                        str(created["forecast_id"]), client_id, symbol,
                        int(created["seq"]), float(created["created_at"]),
                        float(created["p_even"]), float(created["p_odd"]),
                        str(created["prediction"]),
                        json.dumps(created.get("modules", []), separators=(",", ":"), allow_nan=False),
                        ARCHITECTURE_VERSION,
                    ),
                )
            self.db.commit()
            self.prediction_db_saved = True
            self.prediction_db_error = None
            return True
        except Exception as exc:
            try:
                self.db.rollback()
            except Exception:
                pass
            self.prediction_db_saved = False
            self.prediction_db_error = str(exc)[:240]
            return False

    def recent_forecasts(self, client_id: str, symbol: str, limit: int = 25) -> tuple[list[dict[str, Any]], int]:
        if self.db is None:
            return [], 0
        limit = max(1, min(MAX_FORECAST_PAGE, int(limit)))
        try:
            total = self.db.execute(
                "SELECT COUNT(*) FROM forecasts WHERE client_id=? AND symbol=?",
                (client_id, symbol),
            ).fetchone()[0]
            rows = self.db.execute(
                """SELECT forecast_id, seq, created_at, p_even, p_odd, prediction, modules_json,
                          status, actual_digit, actual_parity, hit, brier, resolved_at, architecture_version
                   FROM forecasts WHERE client_id=? AND symbol=?
                   ORDER BY created_at DESC LIMIT ?""",
                (client_id, symbol, limit),
            ).fetchall()
            forecasts = []
            for row in rows:
                try:
                    modules = json.loads(row[6]) if row[6] else []
                except Exception:
                    modules = []
                forecasts.append({
                    "forecast_id": row[0], "seq": row[1], "created_at": row[2],
                    "p_even": row[3], "p_odd": row[4], "prediction": row[5],
                    "modules": modules, "status": row[7], "actual_digit": row[8],
                    "actual_parity": row[9], "hit": (None if row[10] is None else bool(row[10])),
                    "brier": row[11], "resolved_at": row[12],
                    "architecture_version": row[13],
                })
            return forecasts, int(total)
        except Exception as exc:
            self.prediction_db_error = str(exc)[:240]
            return [], 0

    def correlation_report(self, client_id: str, symbol: str) -> dict[str, Any]:
        """Correlacao de probabilidades, sinais, erros e co-erros da versao atual."""
        if self.db is None:
            return _matrix_report([])
        try:
            rows = self.db.execute(
                """SELECT p_even, modules_json, actual_parity, status
                   FROM forecasts
                   WHERE client_id=? AND symbol=? AND status='EVALUATED' AND architecture_version=?
                   ORDER BY resolved_at DESC LIMIT ?""",
                (client_id, symbol, ARCHITECTURE_VERSION, ROLLING_SIZE),
            ).fetchall()
            parsed: list[dict[str, Any]] = []
            for p_even, modules_json, actual_parity, row_status in rows:
                try:
                    modules = json.loads(modules_json) if modules_json else []
                except Exception:
                    modules = []
                parsed.append({
                    "p_even": float(p_even),
                    "modules": modules,
                    "actual_parity": actual_parity,
                    "status": row_status,
                })
            return _matrix_report(parsed)
        except Exception as exc:
            self.prediction_db_error = str(exc)[:240]
            return _matrix_report([])

    def get(self, client_id: str, symbol: str) -> NeuralSession:
        key = (client_id, symbol)
        with self.lock:
            if key not in self.sessions:
                client_keys = {k[0] for k in self.sessions}
                if client_id not in client_keys and len(client_keys) >= MAX_CLIENTS:
                    raise HTTPException(status_code=429, detail="Limite de sessoes neurais atingido.")
                self.sessions[key] = NeuralSession(client_id, symbol)
            session = self.sessions[key]
            session.updated_at = time.time()
            return session

    def save_if_needed(self, force: bool = False) -> None:
        with self.lock:
            self.ticks_since_save += 1
            if force or self.ticks_since_save >= 10:
                self._save()
                self.ticks_since_save = 0

    def snapshot(self, client_id: str, symbol: str, forecast_limit: int = 25) -> dict[str, Any]:
        """Retorna um estado completo mesmo antes do primeiro tick em tempo real."""
        with self.lock:
            session = self.get(client_id, symbol)
            history = list(session.history)
            previous = session.last_response if isinstance(session.last_response, dict) else None
            previous_weights = (
                previous.get("ensemble", {}).get("weights", {})
                if previous and isinstance(previous.get("ensemble"), dict)
                else {}
            )
            modules: list[dict[str, Any]] = []
            for window in WINDOWS:
                model = session.models[window]
                metrics = model.recent_metrics()
                ready = len(history) >= window
                p_even: float | None = None
                if ready:
                    features = _feature_vector(history, window)
                    raw_probability, _ = model.forward(features)
                    shrink = min(1.0, model.n / float(MIN_EVALUATIONS))
                    p_even = 0.5 + (raw_probability - 0.5) * shrink
                modules.append({
                    "window": window,
                    "ready": ready,
                    "history_ready": ready,
                    "p_even": p_even,
                    "p_odd": (1.0 - p_even) if p_even is not None else None,
                    "vote": ("EVEN" if p_even > 0.5 else "ODD" if p_even < 0.5 else "NEUTRAL") if ready and p_even is not None else "NEUTRAL",
                    "samples": model.n,
                    "recent_n": metrics["recent_n"],
                    "accuracy": metrics["accuracy"],
                    "brier": metrics["brier"],
                    "recent_accuracy": metrics["accuracy"],
                    "recent_brier": metrics["brier"],
                    "lifetime_accuracy": (model.correct / model.n) if model.n else None,
                    "specialization": WINDOW_PROFILES[window]["name"],
                    "feature_scales": list(WINDOW_PROFILES[window]["scales"]),
                    "legacy_metrics": session.legacy_model_metrics.get(str(window)),
                    "ensemble_weight": float(previous_weights.get(str(window), 0.0)),
                })

            recent = list(session.ensemble_rolling)
            recent_accuracy = _mean([x["hit"] for x in recent]) if recent else None
            recent_brier = _mean([x["brier"] for x in recent]) if recent else None
            forecasts, forecast_total = self.recent_forecasts(client_id, symbol, forecast_limit)
            correlation = self.correlation_report(client_id, symbol)
            try:
                model_parameters_valid = all(
                    model._validate_parameters() is None for model in session.models.values()
                )
            except Exception:
                model_parameters_valid = False
            math_ok = bool(model_parameters_valid and session.tick_gaps == 0)
            last_ensemble = previous.get("ensemble") if previous else None
            if not isinstance(last_ensemble, dict):
                last_ensemble = {
                    "p_even": 0.5,
                    "p_odd": 0.5,
                    "confidence": 0.5,
                    "active_windows": sum(1 for item in modules if item["ready"]),
                    "full_ensemble": all(item["ready"] for item in modules),
                    "weights": previous_weights,
                }
            # Migra tambem o sinal em memoria de sessoes que vieram da V3
            # anterior, sem apagar os pesos ja aprendidos.
            if "decision" not in last_ensemble:
                votes_even = sum(1 for item in modules if item["ready"] and item.get("vote") == "EVEN")
                votes_odd = sum(1 for item in modules if item["ready"] and item.get("vote") == "ODD")
                votes_neutral = sum(1 for item in modules if item["ready"] and item.get("vote") not in ("EVEN", "ODD"))
                decision = (
                    "EVEN" if votes_even >= MAJORITY_VOTES_REQUIRED
                    else "ODD" if votes_odd >= MAJORITY_VOTES_REQUIRED
                    else "WAIT"
                )
                last_ensemble = {
                    **last_ensemble,
                    "decision": decision,
                    "votes_even": votes_even,
                    "votes_odd": votes_odd,
                    "votes_neutral": votes_neutral,
                    "votes_required": MAJORITY_VOTES_REQUIRED,
                    "vote_agreement": max(votes_even, votes_odd) / max(1, sum(1 for item in modules if item["ready"])),
                    "decision_probability": (
                        float(last_ensemble.get("p_even", 0.5)) if decision == "EVEN"
                        else float(last_ensemble.get("p_odd", 0.5)) if decision == "ODD"
                        else None
                    ),
                }
            if previous is not None:
                previous = {
                    **previous,
                    "ensemble": last_ensemble,
                    "eligible_for_demo_trade": False,
                    "trade_block_reason": "Estado restaurado: aguardando o próximo tick para validar a votação por maioria.",
                }

            return {
                "ok": True,
                "symbol": symbol,
                "history_size": len(history),
                "last_seq": session.last_seq,
                "forecast_count": session.ensemble_n,
                "accuracy": session.ensemble_correct / session.ensemble_n if session.ensemble_n else None,
                "recent_accuracy": recent_accuracy,
                "recent_brier": recent_brier,
                "recent_brier_n": len(recent),
                "brier_reference": 0.25,
                "brier_delta": (recent_brier - 0.25) if recent_brier is not None else None,
                "require_brier_improvement": session.require_brier_improvement,
                "brier_policy_initialized": session.brier_policy_initialized,
                "tick_gaps": session.tick_gaps,
                "math_errors": session.math_errors,
                "resync_count": session.resync_count,
                "modules": modules,
                "ensemble": last_ensemble,
                "correlation": correlation,
                "architecture_version": ARCHITECTURE_VERSION,
                "architecture_migrated": session.architecture_migrated,
                "legacy_model_metrics": session.legacy_model_metrics,
                "legacy_ensemble_metrics": session.legacy_ensemble_metrics,
                "last_prediction": previous,
                "ready_for_review": bool(session.ensemble_n >= MIN_EVALUATIONS and all(item["ready"] for item in modules) and math_ok),
                "eligible_for_demo_trade": False,
                "trade_block_reason": (
                    previous.get("trade_block_reason") if previous else
                    "Aguardando novos ticks para criar previsoes avaliaveis."
                ),
                "math_guard": {
                    "ok": math_ok,
                    "finite_values": True,
                    "dimensions": True,
                    "probability_range": True,
                    "probabilities_sum_to_one": True,
                    "gradient_clipping": True,
                    "tick_gaps": session.tick_gaps,
                    "errors": session.math_errors,
                },
                "forecast_history": forecasts,
                "forecast_total": forecast_total,
                "persistence": self.persistence_status(),
            }

    def reset(self, client_id: str, symbol: str, reset_weights: bool) -> None:
        with self.lock:
            key = (client_id, symbol)
            if key not in self.sessions:
                return
            old = self.sessions[key]
            if reset_weights:
                self.sessions[key] = NeuralSession(client_id, symbol)
            else:
                old.seed([])
            self._save()


NEURAL = NeuralRegistry()


# =============================================================================
# Rotas HTTP
# =============================================================================


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=503, detail="static/index.html nao encontrado na publicacao.")
    return FileResponse(index_file, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})


@app.get("/sw.js", include_in_schema=False)
async def service_worker() -> FileResponse:
    worker_file = STATIC_DIR / "sw.js"
    if not worker_file.is_file():
        raise HTTPException(status_code=404, detail="Service worker nao encontrado.")
    return FileResponse(
        worker_file,
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
    )


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(
        content={
            "status": "ok",
            "app": "Deriv Even/Odd AI",
            "mode": "demo-only",
            "neural_engine": "multi-window-specialized-mlp-v3-majority-vote",
            "trade_direction": "equal-weight-majority-vote-of-six-networks",
            "majority_votes_required": MAJORITY_VOTES_REQUIRED,
            "decision_policy_version": DECISION_POLICY_VERSION,
            "windows": list(WINDOWS),
            "architecture_version": ARCHITECTURE_VERSION,
            "feature_count": FEATURE_COUNT,
            "correlation_minimum_samples": MIN_CORRELATION_SAMPLES,
            "minimum_evaluations": MIN_EVALUATIONS,
            "correlation_refresh_every": CORRELATION_REFRESH_EVERY,
            "state_save_interval_ticks": 10,
            "max_tick_batch": MAX_TICK_BATCH,
            "prediction_storage": NEURAL.persistence_status(),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/accounts")
async def get_demo_accounts(credentials: Credentials) -> JSONResponse:
    records = await _fetch_accounts(credentials.token, credentials.app_id)
    demos = _normalise_demo_accounts(records)
    return JSONResponse(content={"accounts": demos}, headers={"Cache-Control": "no-store"})


@app.post("/api/otp")
async def create_demo_otp(payload: OTPRequest) -> JSONResponse:
    # Revalida a conta no proprio endpoint de OTP; nao confia apenas no filtro da interface.
    records = await _fetch_accounts(payload.token, payload.app_id)
    demos = _normalise_demo_accounts(records)
    if not any(item["account_id"] == payload.account_id for item in demos):
        raise HTTPException(status_code=403, detail="Conta nao autorizada: somente contas DEMO explicitamente identificadas.")

    endpoint = f"{API_BASE}/trading/v1/options/accounts/{quote(payload.account_id, safe='')}/otp"
    try:
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            follow_redirects=False,
            trust_env=True,
        ) as client:
            response = await client.post(endpoint, headers=_headers(payload.token, payload.app_id))
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="A Deriv demorou para gerar a conexao demo.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Nao foi possivel solicitar a conexao demo a Deriv.") from exc

    body = _parse_json_response(response)
    if not response.is_success:
        raise _upstream_http_error(response, body)
    data = body.get("data") if isinstance(body, dict) else None
    ws_url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(ws_url, str) or not ws_url:
        raise HTTPException(status_code=502, detail="A Deriv nao devolveu uma URL WebSocket valida.")

    try:
        parsed = urlsplit(ws_url)
        query = parse_qs(parsed.query, keep_blank_values=True)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="URL WebSocket malformada recebida da Deriv.") from exc

    otp_values = query.get("otp", [])
    is_demo_url = (
        parsed.scheme == "wss"
        and parsed.hostname == "api.derivws.com"
        and parsed.port is None
        and parsed.path == "/trading/v1/options/ws/demo"
        and len(otp_values) == 1
        and bool(otp_values[0])
        and not parsed.username
        and not parsed.password
        and not parsed.fragment
    )
    if not is_demo_url:
        raise HTTPException(status_code=403, detail="Conexao bloqueada: a Deriv nao retornou URL exclusiva de DEMO.")
    return JSONResponse(
        content={"url": ws_url, "mode": "demo"},
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.post("/api/neural/seed")
async def neural_seed(payload: NeuralSeedRequest) -> JSONResponse:
    """Inicializa ou restaura o contexto sem apagar pesos e metricas existentes."""
    with NEURAL.lock:
        session = NEURAL.get(payload.client_id, payload.symbol)
        seed_info = session.seed(payload.digits)
        if seed_info.get("interrupted_forecast_id"):
            NEURAL._write_prediction_events(
                payload.client_id, payload.symbol, None, None,
                str(seed_info["interrupted_forecast_id"]),
            )
        NEURAL.save_if_needed(force=True)
        result = NEURAL.snapshot(payload.client_id, payload.symbol, 30)
        result.update({
            "resumed": bool(seed_info.get("resumed")),
            "message": (
                "Estado neural restaurado; pesos, metricas e previsoes anteriores preservados."
                if seed_info.get("resumed") else
                "Historico inicial carregado como contexto. O aprendizado avaliavel comeca nos proximos ticks."
            ),
        })
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/tick")
async def neural_tick(payload: NeuralTickRequest) -> JSONResponse:
    """Recebe um novo digito, atualiza o modelo e persiste previsao/resultado."""
    request_started = time.perf_counter()
    with NEURAL.lock:
        session = NEURAL.get(payload.client_id, payload.symbol)
        try:
            result = session.process_tick(payload.seq, payload.digit)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ArithmeticError, OverflowError) as exc:
            NEURAL.save_if_needed(force=True)
            raise HTTPException(
                status_code=503,
                detail="Neural Math Guardian bloqueou o calculo. Nenhum sinal de operacao foi autorizado.",
            ) from exc
        if not result.get("duplicate"):
            NEURAL._write_prediction_events(
                payload.client_id,
                payload.symbol,
                result.get("resolved_forecast"),
                result.get("new_forecast"),
            )
        # O histórico de previsões/resultados continua sendo confirmado no SQLite
        # em cada tick. O JSON completo dos pesos é gravado em lotes de 10 ticks,
        # evitando serializar todas as sessões no caminho crítico de cada operação.
        NEURAL.save_if_needed()
        persistence = NEURAL.persistence_status()
        # process_tick já inclui o relatório de correlação em cache; não o consulta de novo.
        result["persistence"] = persistence
        result["server_processing_ms"] = round((time.perf_counter() - request_started) * 1000.0, 2)
        if not result.get("duplicate") and not (
            persistence.get("prediction_history_saved") and persistence.get("model_state_saved")
        ):
            result["eligible_for_demo_trade"] = False
            result["trade_block_reason"] = "Salvamento das previsoes/estado neural falhou; operacao bloqueada ate restabelecer a persistencia."
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/tick_batch")
async def neural_tick_batch(payload: NeuralTickBatchRequest) -> JSONResponse:
    """Processa um lote ordenado de ticks numa única ida e volta HTTP."""
    request_started = time.perf_counter()
    with NEURAL.lock:
        session = NEURAL.get(payload.client_id, payload.symbol)
        result: dict[str, Any] | None = None
        batch_events: list[dict[str, Any]] = []
        for offset, digit in enumerate(payload.digits):
            seq = payload.seq_start + offset
            try:
                tick_result = session.process_tick(seq, int(digit))
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except (ArithmeticError, OverflowError) as exc:
                NEURAL.save_if_needed(force=True)
                raise HTTPException(
                    status_code=503,
                    detail="Neural Math Guardian bloqueou o cálculo. Nenhum sinal de operação foi autorizado.",
                ) from exc

            if tick_result.get("duplicate"):
                # Lotes sempre começam no próximo número de sequência do cliente.
                # Uma duplicação no meio do lote sinaliza dessincronização e não é ignorada.
                if len(payload.digits) == 1 and offset == 0:
                    result = tick_result
                    break
                raise HTTPException(status_code=409, detail="Lote duplicado ou fora de sincronismo. Reenvie o histórico.")

            resolved_event = tick_result.get("resolved_forecast")
            created_event = tick_result.get("new_forecast")
            NEURAL._write_prediction_events(
                payload.client_id,
                payload.symbol,
                resolved_event,
                created_event,
            )
            if resolved_event:
                batch_events.append({"kind": "resolved", "forecast": resolved_event})
            if created_event:
                batch_events.append({"kind": "created", "forecast": created_event})
            NEURAL.save_if_needed()
            result = tick_result

        if result is None:
            raise HTTPException(status_code=503, detail="O lote não produziu uma previsão válida.")

        persistence = NEURAL.persistence_status()
        result["persistence"] = persistence
        result["batch_size"] = len(payload.digits)
        result["batch_seq_start"] = payload.seq_start
        result["batch_events"] = batch_events
        result["server_processing_ms"] = round((time.perf_counter() - request_started) * 1000.0, 2)
        if not result.get("duplicate") and not (
            persistence.get("prediction_history_saved") and persistence.get("model_state_saved")
        ):
            result["eligible_for_demo_trade"] = False
            result["trade_block_reason"] = "Salvamento das previsões/estado neural falhou; operação bloqueada até restabelecer a persistência."
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/state")
async def neural_state(payload: NeuralStateRequest) -> JSONResponse:
    with NEURAL.lock:
        result = NEURAL.snapshot(payload.client_id, payload.symbol, 30)
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/settings")
async def neural_settings(payload: NeuralSettingsRequest) -> JSONResponse:
    with NEURAL.lock:
        session = NEURAL.get(payload.client_id, payload.symbol)
        session.require_brier_improvement = bool(payload.require_brier_improvement)
        session.brier_policy_initialized = True
        session.updated_at = time.time()
        NEURAL.save_if_needed(force=True)
        return JSONResponse(
            content={
                "ok": True,
                "require_brier_improvement": session.require_brier_improvement,
                "message": (
                    "Filtro Brier ativo: o modelo precisa ficar abaixo de 0,25000."
                    if session.require_brier_improvement else
                    "Filtro Brier dispensado: os demais filtros estatisticos e matematicos continuam obrigatorios."
                ),
                "persistence": NEURAL.persistence_status(),
            },
            headers={"Cache-Control": "no-store"},
        )


@app.post("/api/neural/forecasts")
async def neural_forecasts(payload: NeuralForecastRequest) -> JSONResponse:
    with NEURAL.lock:
        forecasts, total = NEURAL.recent_forecasts(payload.client_id, payload.symbol, payload.limit)
        return JSONResponse(
            content={
                "ok": True,
                "symbol": payload.symbol,
                "forecasts": forecasts,
                "total": total,
                "persistence": NEURAL.persistence_status(),
            },
            headers={"Cache-Control": "no-store"},
        )


@app.post("/api/neural/reset")
async def neural_reset(payload: NeuralResetRequest) -> JSONResponse:
    with NEURAL.lock:
        NEURAL.reset(payload.client_id, payload.symbol, payload.reset_weights)
        NEURAL.save_if_needed(force=True)
        return JSONResponse(
            content={"ok": True, "message": "Estado neural reiniciado conforme solicitado."},
            headers={"Cache-Control": "no-store"},
        )

@app.on_event("shutdown")
def save_neural_state_on_shutdown() -> None:
    NEURAL.save_if_needed(force=True)
    if NEURAL.db is not None:
        try:
            NEURAL.db.commit()
            NEURAL.db.close()
        except Exception:
            pass
