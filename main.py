from __future__ import annotations

import re
from urllib.parse import urlparse, parse_qs

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

API_BASE = "https://api.derivws.com"
APP_DIR = __import__("pathlib").Path(__file__).resolve().parent

app = FastAPI(title="Deriv Even/Odd AI", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


class Credentials(BaseModel):
    token: str = Field(min_length=10, max_length=4096)
    app_id: str = Field(min_length=1, max_length=32)


class OTPRequest(Credentials):
    account_id: str = Field(min_length=4, max_length=64)


def _headers(token: str, app_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token.strip()}",
        "Deriv-App-ID": app_id.strip(),
        "Accept": "application/json",
    }


def _safe_upstream_error(status: int, body: dict) -> str:
    errors = body.get("errors") if isinstance(body, dict) else None
    if isinstance(errors, list) and errors:
        message = errors[0].get("message") if isinstance(errors[0], dict) else None
        if message:
            return str(message)[:220]
    if status == 401:
        return "Token inválido, expirado ou App ID incorreto."
    if status == 403:
        return "O token não possui a permissão necessária. Gere um token com escopo trade."
    return f"A Deriv recusou a solicitação (HTTP {status})."


@app.get("/")
async def home():
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/sw.js")
async def service_worker():
    return FileResponse(APP_DIR / "static" / "sw.js", media_type="application/javascript", headers={"Service-Worker-Allowed": "/"})


@app.get("/api/health")
async def health():
    return {"status": "ok", "app": "Deriv Even/Odd AI", "mode": "demo-only"}


@app.post("/api/accounts")
async def get_demo_accounts(credentials: Credentials):
    """List only demo options accounts. Tokens are used in-memory for this request only."""
    app_id = credentials.app_id.strip()
    if not re.fullmatch(r"[0-9]{1,32}", app_id):
        raise HTTPException(status_code=400, detail="O App ID deve conter apenas números.")

    try:
        async with httpx.AsyncClient(timeout=18.0, follow_redirects=False) as client:
            response = await client.get(
                f"{API_BASE}/trading/v1/options/accounts",
                headers=_headers(credentials.token, app_id),
            )
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Não foi possível alcançar a API da Deriv.")

    try:
        body = response.json()
    except ValueError:
        body = {}
    if not response.is_success:
        raise HTTPException(status_code=response.status_code if response.status_code < 500 else 502,
                            detail=_safe_upstream_error(response.status_code, body))

    data = body.get("data", body) if isinstance(body, dict) else body
    if isinstance(data, dict):
        accounts = data.get("accounts") or data.get("items") or []
    elif isinstance(data, list):
        accounts = data
    else:
        accounts = []

    demos = []
    for account in accounts:
        if not isinstance(account, dict):
            continue
        account_type = str(account.get("account_type") or account.get("type") or "").lower()
        is_demo = account_type == "demo" or account.get("is_virtual") is True or account.get("is_demo") is True
        if not is_demo:
            continue
        account_id = account.get("account_id") or account.get("id")
        if not account_id:
            continue
        demos.append({
            "account_id": str(account_id),
            "account_type": "demo",
            "currency": str(account.get("currency") or ""),
            "name": str(account.get("account_name") or account.get("name") or "Conta demonstração"),
        })

    return {"accounts": demos}


@app.post("/api/otp")
async def create_demo_otp(payload: OTPRequest):
    """Create a one-use WebSocket OTP and reject any non-demo endpoint."""
    app_id = payload.app_id.strip()
    account_id = payload.account_id.strip()
    if not re.fullmatch(r"[0-9]{1,32}", app_id):
        raise HTTPException(status_code=400, detail="O App ID deve conter apenas números.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", account_id):
        raise HTTPException(status_code=400, detail="Identificador de conta inválido.")

    try:
        async with httpx.AsyncClient(timeout=18.0, follow_redirects=False) as client:
            response = await client.post(
                f"{API_BASE}/trading/v1/options/accounts/{account_id}/otp",
                headers=_headers(payload.token, app_id),
            )
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Não foi possível alcançar a API da Deriv.")

    try:
        body = response.json()
    except ValueError:
        body = {}
    if not response.is_success:
        raise HTTPException(status_code=response.status_code if response.status_code < 500 else 502,
                            detail=_safe_upstream_error(response.status_code, body))

    ws_url = (body.get("data") or {}).get("url") if isinstance(body, dict) else None
    if not isinstance(ws_url, str):
        raise HTTPException(status_code=502, detail="A Deriv não devolveu um endereço WebSocket válido.")

    parsed = urlparse(ws_url)
    query = parse_qs(parsed.query)
    if (parsed.scheme != "wss" or parsed.hostname != "api.derivws.com"
            or parsed.path != "/trading/v1/options/ws/demo" or not query.get("otp")):
        raise HTTPException(status_code=403,
                            detail="Conta real bloqueada. Este bot foi desenvolvido para operar somente em demonstração.")

    # The OTP is short-lived and one-use. It is returned to the browser, never persisted.
    return {"url": ws_url, "mode": "demo"}
