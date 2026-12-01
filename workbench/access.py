"""Public walkthrough and cookie-gated access to the live API."""
import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from workbench.service import create_app

SESSION_COOKIE = "dspyui_session"
SESSION_SECONDS = 8 * 60 * 60
ASSETS = Path(__file__).resolve().parent / "static"


class SignIn(BaseModel):
    code: str = Field(min_length=1, max_length=256)


def seal(value: str, key: str) -> str:
    signature = hmac.new(key.encode(), value.encode(), hashlib.sha256).hexdigest()
    return f"{value}.{signature}"


def unseal(token: str, key: str) -> str | None:
    value, separator, signature = token.rpartition(".")
    if not separator or not signature.isascii():
        return None
    expected = seal(value, key).rsplit(".", 1)[1]
    return value if hmac.compare_digest(signature, expected) else None


def create_site(
    jobs=None,
    *,
    access_code: str | None = None,
    signing_key: str | None = None,
    secure_cookies: bool | None = None,
) -> FastAPI:
    app = create_app(jobs=jobs)
    access_code = access_code or os.environ.get("DSPYUI_ACCESS_CODE", "")
    signing_key = signing_key or os.environ.get("DSPYUI_SIGNING_KEY", "")
    if secure_cookies is None:
        secure_cookies = os.environ.get("DSPYUI_SECURE_COOKIES") == "1"

    def session_owner(request: Request) -> str | None:
        token = request.cookies.get(SESSION_COOKIE)
        if not token or not signing_key:
            return None
        value = unseal(token, signing_key)
        if value is None:
            return None
        owner, _, expires = value.partition(".")
        if not owner or not expires.isdigit() or int(expires) <= time.time():
            return None
        return owner

    @app.middleware("http")
    async def protect_live_api(request: Request, call_next):
        path = request.url.path
        is_api = path == "/api" or path.startswith("/api/")
        if is_api and request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin:
                source = urlsplit(origin)
                same_host = source.netloc == request.headers.get("host")
                valid_scheme = source.scheme == "https" or (
                    not secure_cookies and source.scheme == "http"
                )
                if not same_host or not valid_scheme:
                    return JSONResponse({"detail": "Invalid origin."}, status_code=403)
        if is_api:
            request.state.owner = session_owner(request)
            if path != "/api/session" and not request.state.owner:
                return JSONResponse(
                    {"detail": "Sign in to use the live workbench."},
                    status_code=401,
                    headers={"Cache-Control": "no-store"},
                )
        response = await call_next(request)
        if is_api:
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
            "form-action 'self'; img-src 'self' data:"
        )
        return response

    @app.get("/api/session")
    def session(request: Request):
        return {"authenticated": bool(request.state.owner)}

    @app.post("/api/session")
    def sign_in(form: SignIn):
        if not access_code or not signing_key:
            return JSONResponse(
                {"detail": "The live workbench is unavailable."}, status_code=503
            )
        if not hmac.compare_digest(form.code.encode(), access_code.encode()):
            return JSONResponse({"detail": "Incorrect access code."}, status_code=401)
        owner = secrets.token_urlsafe(18)
        expires = int(time.time()) + SESSION_SECONDS
        response = JSONResponse({"authenticated": True})
        response.set_cookie(
            SESSION_COOKIE,
            seal(f"{owner}.{expires}", signing_key),
            max_age=SESSION_SECONDS,
            secure=secure_cookies,
            httponly=True,
            samesite="strict",
        )
        return response

    @app.delete("/api/session")
    def sign_out():
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(
            SESSION_COOKIE, secure=secure_cookies, httponly=True, samesite="strict"
        )
        return response

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(ASSETS / "index.html")

    app.mount("/assets", StaticFiles(directory=ASSETS, check_dir=False), name="assets")
    return app
