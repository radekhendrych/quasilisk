"""Local account enrollment for the public ChatGPT-plan Responses transport."""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import tempfile
import time
from urllib import error, parse, request
import uuid
import webbrowser

from .domain import DomainError

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
TOKEN_URL = ISSUER + "/api/accounts/oauth/token"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + PLAN_SCOPE


class AccountError(DomainError):
    """Safe diagnostic. OAuth codes, server bodies and tokens stay private."""


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def open_once(req, timeout):
    return request.build_opener(_NoRedirect()).open(req, timeout=timeout)


def _json_request(url, *, form=None, bearer=None):
    headers = {"Accept": "application/json"}
    if bearer:
        headers["Authorization"] = "Bearer " + bearer
    data = parse.urlencode(form).encode() if form is not None else None
    try:
        with open_once(request.Request(url, data=data, headers=headers), 30) as response:
            value = json.load(response)
    except error.HTTPError as exc:
        exc.close()
        raise AccountError(f"ChatGPT account service returned HTTP {exc.code}") from None
    except (OSError, ValueError):
        raise AccountError("ChatGPT account service did not return valid JSON") from None
    if not isinstance(value, dict):
        raise AccountError("ChatGPT account service returned an invalid object")
    return value


def _directory():
    root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "quasilisk" / "chatgpt"


@contextmanager
def _locked():
    path = _directory()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise AccountError("ChatGPT credential directory must be owned by this user with mode 0700")
    fd = os.open(path / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield path


def _read(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return {}
    with os.fdopen(fd) as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise AccountError("ChatGPT credential file requires private owner-only permissions")
        try:
            record = json.load(stream)
        except ValueError:
            raise AccountError("Invalid local ChatGPT account record") from None
        if not isinstance(record, dict):
            raise AccountError("Invalid local ChatGPT account record")
        return record


def _save(path, value):
    fd, filename = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(filename, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(filename).unlink(missing_ok=True)


def _verify_identity(token, client_id, nonce=None):
    try:
        import jwt
        from jwt.algorithms import RSAAlgorithm
    except ImportError:
        raise AccountError("Install requirements-chatgpt.txt in the Python environment used for login") from None
    try:
        header = jwt.get_unverified_header(token)
        keys = _json_request(ISSUER + "/.well-known/jwks.json")["keys"]
        key, = [k for k in keys if k.get("kid") == header["kid"] and k.get("kty") == "RSA"
                and k.get("use", "sig") == "sig" and k.get("alg", "RS256") == "RS256"]
        claims = jwt.decode(token, RSAAlgorithm.from_jwk(key), algorithms=["RS256"],
                            issuer=ISSUER, audience=client_id, options={"require": ["sub", "exp", "iat", "aud", "iss"]})
        if claims.get("azp", client_id) != client_id or (nonce is not None and claims.get("nonce") != nonce):
            raise ValueError
        if isinstance(claims["aud"], list) and len(claims["aud"]) > 1 and claims.get("azp") != client_id:
            raise ValueError
        if not isinstance(claims["sub"], str) or not claims["sub"]:
            raise ValueError
        return claims["sub"]
    except (ValueError, KeyError, TypeError, jwt.PyJWTError):
        raise AccountError("ChatGPT identity token verification failed") from None


def _tokens(response, prior, client, nonce=None):
    access = response.get("access_token")
    refresh = response.get("refresh_token")
    scopes = response.get("scope", prior.get("scope") if nonce is None else None)
    lifetime = response.get("expires_in")
    if (str(response.get("token_type", "")).lower() != "bearer" or not isinstance(scopes, str)
            or not {PLAN_SCOPE, "resource.invoke"}.issubset(scopes.split())
            or not isinstance(access, str) or not access or not isinstance(refresh, str) or not refresh
            or type(lifetime) is not int or lifetime <= 0):
        raise AccountError("ChatGPT did not grant renewable plan-inference access")
    subject = prior.get("sub")
    identity = response.get("id_token")
    if nonce is not None or identity is not None:
        verified = _verify_identity(identity, client, nonce)
        if subject and verified != subject:
            raise AccountError("ChatGPT registration changed account identity")
        subject = verified
    if not subject:
        raise AccountError("ChatGPT registration has no verified identity")
    return {"client_id": client, "sub": subject, "scope": scopes, "access_token": access,
            "id_token": identity or prior.get("id_token"),
            "refresh_token": refresh, "expires_at": int(time.time()) + lifetime,
            "included_only_confirmed": prior.get("included_only_confirmed", False)}


def _authorize(authority_params, state):
    callback = {}
    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *args):
            pass

        def do_GET(self):
            url = parse.urlsplit(self.path)
            fields = parse.parse_qs(url.query)
            if (self.headers.get("Host") != self.server.expected_host or url.path != "/auth/callback"
                    or fields.get("state") != [state] or any(len(values) != 1 for values in fields.values())):
                self.send_error(400)
                return
            callback.update({k: v[0] for k, v in fields.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b"Return to the Quasilisk terminal to finish sign-in.")

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.expected_host = f"127.0.0.1:{server.server_port}"
        redirect = f"http://{server.expected_host}/auth/callback"
        params = {**authority_params, "redirect_uri": redirect}
        authorize_url = ISSUER + "/api/accounts/authorize?"
        print("Continue with ChatGPT in your browser.", flush=True)
        opened = webbrowser.open(authorize_url + parse.urlencode(params))
        if not opened or "id_token_hint" not in params:
            # A manual sign-in may show the account picker. Never print an ID token.
            params.pop("id_token_hint", None)
            print("Manual sign-in URL:\n" + authorize_url + parse.urlencode(params), flush=True)
        deadline = time.monotonic() + 300
        while not callback and time.monotonic() < deadline:
            server.timeout = max(0, deadline - time.monotonic())
            server.handle_request()
    if "error" in callback or not callback.get("code"):
        raise AccountError("ChatGPT sign-in was declined or expired")
    return callback, redirect


def login():
    # Keep one local active registration. Reauthorization preserves its account binding.
    with _locked() as directory:
        path = directory / "session.json"
        prior = _read(path)
        host_path = directory / "host.json"
        host = _read(host_path)
        if not host:
            host = {"id": uuid.uuid4().urn}
            _save(host_path, host)
        state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        params = {"client_id": prior.get("client_id", "dynamic_agent_client"), "response_type": "code",
                  "ext_agent_host_id": host["id"], "scope": SCOPES, "resource": RESOURCE,
                  "state": state, "nonce": nonce, "code_challenge": challenge, "code_challenge_method": "S256"}
        if not prior:
            params["agent_name_hint"] = "Quasilisk"
        elif prior.get("id_token"):
            params["id_token_hint"] = prior["id_token"]
        callback, redirect = _authorize(params, state)
        client = callback.get("client_id", prior.get("client_id"))
        if not client or client == "dynamic_agent_client" or prior and client != prior["client_id"]:
            raise AccountError("ChatGPT sign-in did not return the expected issued client ID")
        if not prior:
            # Preserve the issued registration even when the code exchange needs repeating.
            _save(path, {"client_id": client})
        response = _json_request(TOKEN_URL, form={"grant_type": "authorization_code", "client_id": client,
                               "code": callback["code"], "code_verifier": verifier, "redirect_uri": redirect,
                               "resource": RESOURCE})
        record = _tokens(response, prior, client, nonce)
        record["included_only_confirmed"] = False
        _save(path, record)
        print("In your personal ChatGPT account, open Settings → Usage. Verify that apps cannot use credits, "
              "or save a weekly app limit below 100% for Quasilisk. Keep that protection enabled while using this registration.")
        if input("Type INCLUDED ONLY after verifying the saved setting: ").strip() != "INCLUDED ONLY":
            raise AccountError("Account enrolled; inference remains disabled until spending protection is confirmed")
        record["included_only_confirmed"] = True
        _save(path, record)
    print("ChatGPT sign-in complete. Included-plan dispatch is enabled for this registration.")


def access_token():
    with _locked() as directory:
        path = directory / "session.json"
        record = _read(path)
        if record.get("included_only_confirmed") is not True:
            raise AccountError("Run python3 -m quasilisk.chatgpt_auth login and verify your included-only spending setting")
        required_text = ("client_id", "sub", "scope", "refresh_token", "access_token")
        if (not all(isinstance(record.get(key), str) and record[key] for key in required_text)
                or type(record.get("expires_at")) is not int
                or not {PLAN_SCOPE, "resource.invoke"}.issubset(record["scope"].split())):
            raise AccountError("Invalid ChatGPT plan registration; repeat account setup")
        if record["expires_at"] <= time.time() + 30:
            response = _json_request(TOKEN_URL, form={"grant_type": "refresh_token", "client_id": record["client_id"],
                                   "refresh_token": record["refresh_token"], "resource": RESOURCE})
            record = _tokens(response, record, record["client_id"])
            _save(path, record)
        return record["access_token"]


def available_models():
    catalog = _json_request(RESOURCE + "/models", bearer=access_token())
    entries = catalog.get("models")
    if not isinstance(entries, list) or not all(isinstance(item, dict) and isinstance(item.get("slug"), str)
                                                for item in entries):
        raise AccountError("Invalid ChatGPT plan model catalog")
    return entries


def check_models(models):
    available = {item["slug"] for item in available_models()}
    missing = models - available
    if missing:
        raise AccountError("ChatGPT plan model catalog does not include: " + ", ".join(sorted(missing)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("login", "status", "models", "logout"))
    action = parser.parse_args().action
    try:
        if action == "login":
            login()
        elif action == "models":
            for model in available_models():
                if model.get("visibility") == "list":
                    print(model["slug"])
        else:
            with _locked() as directory:
                path = directory / "session.json"
                record = _read(path)
                if action == "status":
                    print("Included-only setting confirmed." if record.get("included_only_confirmed")
                          else "Account setup required.")
                elif record.get("refresh_token"):
                    revocation = parse.urlencode({"token": record["refresh_token"], "token_type_hint": "refresh_token",
                                                  "client_id": record["client_id"]}).encode()
                    try:
                        with open_once(request.Request(ISSUER + "/api/accounts/oauth/revoke", data=revocation), 30):
                            pass
                    except OSError:
                        raise AccountError("Signed out locally. Remote revocation was unconfirmed. "
                                           "Disconnect Quasilisk in ChatGPT Settings.") from None
                    finally:
                        _save(path, {"client_id": record["client_id"], "sub": record["sub"]})
                    print("ChatGPT registration signed out.")
    except (AccountError, OSError, EOFError, KeyError, KeyboardInterrupt) as exc:
        parser.exit(1, (str(exc) if isinstance(exc, AccountError) else "Account operation did not complete") + "\n")


if __name__ == "__main__":
    main()
