"""Backend do Deriv Even/Odd AI.

Compatível com o painel estático em /static e com a API REST atual
Options Setup da Deriv. O backend só emite URLs WebSocket de DEMO.

Variáveis/segredos: o PAT é recebido por HTTPS no corpo de uma requisição,
utilizado apenas em memória durante essa requisição e nunca gravado em disco.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import httpx
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

API_BASE = "https://api.derivws.com"
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

# O App ID da aplicação é enviado no cabeçalho Deriv-App-ID.
# Aceitamos letras, números e separadores comuns; a Deriv confirma se existe.
APP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
ACCOUNT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

HTTP_TIMEOUT = httpx.Timeout(20.0, connect=8.0)

if not STATIC_DIR.is_dir():
    raise RuntimeError(
        f"Pasta obrigatória não encontrada: {STATIC_DIR}. "
        "Coloque index.html e os demais arquivos dentro de static/."
    )

app = FastAPI(
    title="Deriv Even/Odd AI",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Modelos de entrada
# ---------------------------------------------------------------------------

class Credentials(BaseModel):
    """Credenciais temporárias enviadas pelo painel para uma chamada REST."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    token: str = Field(min_length=10, max_length=4096)
    app_id: str = Field(min_length=1, max_length=128)

    @field_validator("token")
    @classmethod
    def validate_token(cls, value: str) -> str:
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("O token PAT não pode estar vazio nem conter espaços.")
        return value

    @field_validator("app_id")
    @classmethod
    def validate_app_id(cls, value: str) -> str:
        if not APP_ID_PATTERN.fullmatch(value):
            raise ValueError(
                "Formato do App ID inválido. Use o identificador da aplicação "
                "registrada na Deriv, sem espaços."
            )
        return value


class OTPRequest(Credentials):
    account_id: str = Field(min_length=4, max_length=64)

    @field_validator("account_id")
    @classmethod
    def validate_account_id(cls, value: str) -> str:
        if not ACCOUNT_ID_PATTERN.fullmatch(value):
            raise ValueError("Formato do identificador da conta inválido.")
        return value


# ---------------------------------------------------------------------------
# Funções auxiliares da API Deriv
# ---------------------------------------------------------------------------

def _headers(token: str, app_id: str) -> dict[str, str]:
    """Cabeçalhos exigidos pela Deriv para autenticação PAT."""
    return {
        "Authorization": f"Bearer {token}",
        "Deriv-App-ID": app_id,
        "Accept": "application/json",
    }


def _extract_error_message(body: Any) -> str | None:
    if not isinstance(body, dict):
        return None

    errors = body.get("errors")
    if isinstance(errors, list) and errors:
        first = errors[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, str) and message.strip():
                # Evita que uma resposta extensa do provedor seja exposta no painel.
                return " ".join(message.split())[:220]

    return None


def _upstream_http_error(response: httpx.Response, body: Any) -> HTTPException:
    """Converte erros da Deriv em mensagens úteis sem expor cabeçalhos/segredos."""
    upstream_status = response.status_code
    message = _extract_error_message(body)

    if upstream_status == 401:
        detail = (
            "A Deriv não autorizou o pedido. Confira o Token PAT e o App ID da "
            "aplicação registrada. Não use o ID da conta no campo App ID."
        )
    elif upstream_status == 403:
        detail = (
            "A Deriv negou o acesso. Confira se o Token PAT tem a permissão "
            "trade e se pertence à aplicação indicada pelo App ID."
        )
    elif upstream_status == 404:
        detail = "A conta ou o recurso não foi encontrado na Deriv."
    elif upstream_status == 429:
        detail = "A Deriv limitou temporariamente as requisições. Aguarde e tente novamente."
    elif 400 <= upstream_status < 500:
        detail = message or f"A Deriv recusou os parâmetros (HTTP {upstream_status})."
    else:
        detail = "A API da Deriv apresentou uma falha temporária. Tente novamente mais tarde."

    local_status = upstream_status if 400 <= upstream_status < 500 else status.HTTP_502_BAD_GATEWAY
    return HTTPException(status_code=local_status, detail=detail)


def _parse_json_response(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="A Deriv devolveu uma resposta que não está em formato JSON.",
        ) from exc


def _account_records(body: Any) -> list[dict[str, Any]]:
    """Normaliza os formatos documentados de resposta de contas.

    A API pode devolver `data` como lista, e certos endpoints de conta
    devolvem um único objeto em `data`. Também toleramos `accounts`/`items`.
    """
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Formato inesperado na resposta de contas da Deriv.",
        )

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
        else:
            # Alguns envelopes podem colocar os resultados em data.data.
            nested = data.get("data")
            if isinstance(nested, list):
                records = nested
            else:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="A resposta de contas da Deriv não contém uma lista reconhecível.",
                )
    else:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Formato inesperado na resposta de contas da Deriv.",
        )

    return [item for item in records if isinstance(item, dict)]


def _is_demo_account(account: dict[str, Any]) -> bool:
    """Só classifica como demo quando a resposta identifica isso explicitamente."""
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
        name = (
            account.get("account_name")
            or account.get("name")
            or account.get("label")
            or "Conta demonstração"
        )

        demos.append(
            {
                "account_id": account_id,
                "account_type": "demo",
                "currency": str(currency),
                "name": str(name),
            }
        )

    return demos


async def _fetch_accounts(token: str, app_id: str) -> list[dict[str, Any]]:
    """Consulta as contas Options da Deriv usando PAT + App ID."""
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
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="A Deriv demorou para responder. Tente novamente.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Não foi possível conectar à API da Deriv. Verifique a conexão e tente novamente.",
        ) from exc

    body = _parse_json_response(response)
    if not response.is_success:
        raise _upstream_http_error(response, body)

    return _account_records(body)


# ---------------------------------------------------------------------------
# Rotas do aplicativo
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="O arquivo static/index.html não foi encontrado na publicação.",
        )
    return FileResponse(index_file, headers={"Cache-Control": "no-cache"})


@app.get("/sw.js", include_in_schema=False)
async def service_worker() -> FileResponse:
    worker_file = STATIC_DIR / "sw.js"
    if not worker_file.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Service worker não encontrado.")
    return FileResponse(
        worker_file,
        media_type="application/javascript",
        headers={
            "Service-Worker-Allowed": "/",
            "Cache-Control": "no-cache",
        },
    )


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(
        content={"status": "ok", "app": "Deriv Even/Odd AI", "mode": "demo-only"},
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/accounts")
async def get_demo_accounts(credentials: Credentials) -> JSONResponse:
    """Retorna somente contas identificadas explicitamente pela Deriv como demo."""
    records = await _fetch_accounts(credentials.token, credentials.app_id)
    demos = _normalise_demo_accounts(records)

    return JSONResponse(
        content={"accounts": demos},
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/otp")
async def create_demo_otp(payload: OTPRequest) -> JSONResponse:
    """Emite OTP somente depois de confirmar que a conta pertence ao grupo demo.

    Além do filtro do endpoint /api/accounts, fazemos a verificação novamente
    aqui. Assim, uma chamada manual ao endpoint não consegue pedir OTP para uma
    conta real e receber uma URL de negociação real.
    """
    records = await _fetch_accounts(payload.token, payload.app_id)
    demos = _normalise_demo_accounts(records)
    selected_account = payload.account_id

    if not any(item["account_id"] == selected_account for item in demos):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Conta não autorizada: este bot só permite contas que a Deriv "
                "identifique explicitamente como DEMO."
            ),
        )

    # O ID é validado por regex antes de ser colocado no caminho da URL.
    encoded_account_id = quote(selected_account, safe="")
    endpoint = f"{API_BASE}/trading/v1/options/accounts/{encoded_account_id}/otp"

    try:
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            follow_redirects=False,
            trust_env=True,
        ) as client:
            response = await client.post(
                endpoint,
                headers=_headers(payload.token, payload.app_id),
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="A Deriv demorou para gerar a conexão demo. Tente novamente.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Não foi possível solicitar a conexão demo à Deriv.",
        ) from exc

    body = _parse_json_response(response)
    if not response.is_success:
        raise _upstream_http_error(response, body)

    data = body.get("data") if isinstance(body, dict) else None
    ws_url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(ws_url, str) or not ws_url:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="A Deriv não devolveu uma URL WebSocket válida para a conta demo.",
        )

    # Verificação estrita: nunca entregar URL real, host alternativo ou OTP vazio.
    try:
        parsed = urlsplit(ws_url)
        query = parse_qs(parsed.query, keep_blank_values=True)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="A Deriv devolveu uma URL WebSocket malformada.",
        ) from exc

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
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Conexão bloqueada: a Deriv não retornou um endereço exclusivo "
                "de conta demo. Nenhuma URL foi entregue ao navegador."
            ),
        )

    # O OTP é de uso único e expira rapidamente. Não armazenar nem registrar.
    return JSONResponse(
        content={"url": ws_url, "mode": "demo"},
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )
