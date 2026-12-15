"""Google service-account sign-in for Vertex AI, with the standard library only.

A service account key is a JSON file Google Cloud gives you (IAM & admin >
Service accounts > Keys > Add key > JSON). To call Vertex AI, the app signs a
short statement with the key's private key and trades it at Google's token
address for an access token that works for about an hour:

    key file  ->  signed statement (a JWT, RS256)  ->  POST token_uri  ->  access token

The private key is used only to sign, on this computer. It is never sent
anywhere; only the signed statement and, later, the access token leave it.
Nothing here writes the key, the statement, or a token to a log.

RS256 is RSA PKCS#1 v1.5 with SHA-256. It is written out below (about forty
lines) so the app needs no extra package for one signature an hour; each
signature is checked against the public half of the key before it is used.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from pathlib import Path

import requests

SCOPE = "https://www.googleapis.com/auth/cloud-platform"
DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"
TOKEN_LIFETIME_SECONDS = 3600
REFRESH_MARGIN_SECONDS = 300
TOKEN_TIMEOUT_SECONDS = 20.0
MAX_KEY_FILE_BYTES = 64 * 1024
# DER prefix of DigestInfo for SHA-256 (RFC 8017, section 9.2).
_SHA256_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")

_tokens: dict[str, tuple[str, float]] = {}
_tokens_lock = threading.Lock()


class ServiceAccountError(ValueError):
    """The service account key cannot be used. The message is safe to show."""


# ------------------------------------------------------------------ the key --

def load_key(value: str) -> dict:
    """The service account key from what the user saved: the JSON itself, or the
    path of the JSON file. Raises ServiceAccountError with a plain reason."""
    text = (value or "").strip()
    if not text:
        raise ServiceAccountError("No service account key is saved.")
    if not text.startswith("{"):
        path = Path(text).expanduser()
        try:
            if path.stat().st_size > MAX_KEY_FILE_BYTES:
                raise ServiceAccountError("The service account key file is too large to be a key file.")
            text = path.read_text(encoding="utf-8")
        except ServiceAccountError:
            raise
        except OSError:
            raise ServiceAccountError("The service account key file could not be read. Check the path.") from None
    try:
        # strict=False: a key pasted with real line breaks inside the private key still loads.
        key = json.loads(text, strict=False)
    except ValueError:
        raise ServiceAccountError("The service account key is not valid JSON. Paste the whole key file.") from None
    if not isinstance(key, dict) or key.get("type") != "service_account":
        raise ServiceAccountError("This is not a service account key (its \"type\" is not \"service_account\").")
    for field in ("client_email", "private_key"):
        if not isinstance(key.get(field), str) or not key[field].strip():
            raise ServiceAccountError(f"The service account key has no {field}.")
    return key


def _read_length(data: bytes, at: int) -> tuple[int, int]:
    first = data[at]
    if first < 0x80:
        return first, at + 1
    count = first & 0x7F
    return int.from_bytes(data[at + 1:at + 1 + count], "big"), at + 1 + count


def _read_item(data: bytes, at: int) -> tuple[int, bytes, int]:
    """(tag, content, next position) of the DER item at `at`."""
    tag = data[at]
    length, start = _read_length(data, at + 1)
    return tag, data[start:start + length], start + length


def _sequence(data: bytes) -> list[tuple[int, bytes]]:
    items, at = [], 0
    while at < len(data):
        tag, content, at = _read_item(data, at)
        items.append((tag, content))
    return items


def rsa_numbers(private_key_pem: str) -> tuple[int, int, int]:
    """(n, e, d) from a PEM private key: PKCS#8 ("BEGIN PRIVATE KEY", what Google
    issues) or PKCS#1 ("BEGIN RSA PRIVATE KEY")."""
    try:
        lines = [line.strip() for line in private_key_pem.replace("\\n", "\n").strip().splitlines()]
        pkcs1 = "RSA PRIVATE KEY" in lines[0]
        der = base64.b64decode("".join(line for line in lines if line and not line.startswith("-----")))
        tag, body, _ = _read_item(der, 0)
        if tag != 0x30:
            raise ValueError
        if not pkcs1:
            # PrivateKeyInfo ::= SEQUENCE { version, algorithm, privateKey OCTET STRING }
            parts = _sequence(body)
            inner = next(content for item_tag, content in parts if item_tag == 0x04)
            tag, body, _ = _read_item(inner, 0)
            if tag != 0x30:
                raise ValueError
        # RSAPrivateKey ::= SEQUENCE { version, n, e, d, ... }
        numbers = [int.from_bytes(content, "big") for item_tag, content in _sequence(body)[:4] if item_tag == 0x02]
        _version, n, e, d = numbers
    except Exception:  # noqa: BLE001 - any parsing problem is the same answer
        raise ServiceAccountError("The private key in the service account key could not be read.") from None
    if n.bit_length() < 2048:
        raise ServiceAccountError("The private key in the service account key is too short.")
    return n, e, d


def sign_rs256(message: bytes, n: int, e: int, d: int) -> bytes:
    """RSASSA-PKCS1-v1_5 with SHA-256."""
    size = (n.bit_length() + 7) // 8
    digest_info = _SHA256_PREFIX + hashlib.sha256(message).digest()
    padded = b"\x00\x01" + b"\xff" * (size - len(digest_info) - 3) + b"\x00" + digest_info
    as_number = int.from_bytes(padded, "big")
    signature = pow(as_number, d, n)
    if pow(signature, e, n) != as_number:
        raise ServiceAccountError("The private key in the service account key is damaged.")
    return signature.to_bytes(size, "big")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def signed_statement(key: dict, now: float | None = None) -> str:
    """The JWT that asks Google for an access token for this service account."""
    now = int(time.time() if now is None else now)
    header = {"alg": "RS256", "typ": "JWT"}
    if key.get("private_key_id"):
        header["kid"] = key["private_key_id"]
    claims = {"iss": key["client_email"], "scope": SCOPE, "aud": key.get("token_uri") or DEFAULT_TOKEN_URI,
              "iat": now, "exp": now + TOKEN_LIFETIME_SECONDS}
    signing_input = f"{_b64(json.dumps(header, separators=(',', ':')).encode())}.{_b64(json.dumps(claims, separators=(',', ':')).encode())}"
    n, e, d = rsa_numbers(key["private_key"])
    return f"{signing_input}.{_b64(sign_rs256(signing_input.encode('ascii'), n, e, d))}"


# ---------------------------------------------------------------- the token --

def _token_uri(key: dict) -> str:
    uri = key.get("token_uri") or DEFAULT_TOKEN_URI
    # The key file names the address; only Google's own is accepted, so an edited
    # file cannot send the signed statement somewhere else.
    if not isinstance(uri, str) or not uri.startswith(("https://oauth2.googleapis.com/", "https://accounts.google.com/")):
        raise ServiceAccountError("The service account key names a token address that is not Google's.")
    return uri


def load_sign_in(path) -> dict:
    """The sign-in file Google's tool saves (vvl/google_signin.py): a person's sign-in
    ("authorized_user"), or a service account key someone pointed the tool at."""
    try:
        path = Path(path)
        if path.stat().st_size > MAX_KEY_FILE_BYTES:
            raise ValueError
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ServiceAccountError("The saved Google sign-in could not be read. Sign in again on the Keys tab.") from None
    kind = data.get("type") if isinstance(data, dict) else None
    if kind == "service_account":
        return load_key(json.dumps(data))
    if kind != "authorized_user" or not all(isinstance(data.get(k), str) and data[k]
                                            for k in ("client_id", "client_secret", "refresh_token")):
        raise ServiceAccountError("This kind of Google sign-in is not supported. Sign in again on the Keys tab.")
    return data


def _user_token(sign_in: dict, post, now) -> tuple[str, float]:
    """Trade a person's saved sign-in (its refresh token) for an access token."""
    try:
        response = (post or requests.post)(
            DEFAULT_TOKEN_URI, timeout=TOKEN_TIMEOUT_SECONDS, allow_redirects=False,
            data={"grant_type": "refresh_token", "client_id": sign_in["client_id"],
                  "client_secret": sign_in["client_secret"], "refresh_token": sign_in["refresh_token"]})
    except requests.RequestException as exc:
        raise ServiceAccountError(f"Could not reach Google to renew the sign-in ({type(exc).__name__}).") from None
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code != 200 or not isinstance(body, dict) or not body.get("access_token"):
        if isinstance(body, dict) and body.get("error") in ("invalid_grant", "invalid_rapt"):
            raise ServiceAccountError("The Google sign-in has ended. Sign in again on the Keys tab.")
        raise ServiceAccountError(f"Google did not renew the sign-in (HTTP {response.status_code}).")
    lifetime = body.get("expires_in") if isinstance(body.get("expires_in"), (int, float)) else TOKEN_LIFETIME_SECONDS
    return str(body["access_token"]), now() + float(lifetime)


def is_person(credentials: dict) -> bool:
    """True for a person's sign-in (not a service account)."""
    return credentials.get("type") == "authorized_user"


def access_token(key: dict, *, post=None, now=time.time) -> str:
    """An access token for the service account or signed-in person, reused until shortly before it ends."""
    if is_person(key):
        cache_key = f"user|{key['client_id']}|{hashlib.sha256(key['refresh_token'].encode()).hexdigest()[:16]}"
        with _tokens_lock:
            held = _tokens.get(cache_key)
            if held and held[1] - REFRESH_MARGIN_SECONDS > now():
                return held[0]
        token, until = _user_token(key, post, now)
        with _tokens_lock:
            _tokens[cache_key] = (token, until)
        return token
    cache_key = f"{key['client_email']}|{key.get('private_key_id') or hashlib.sha256(key['private_key'].encode()).hexdigest()[:16]}"
    with _tokens_lock:
        held = _tokens.get(cache_key)
        if held and held[1] - REFRESH_MARGIN_SECONDS > now():
            return held[0]
    uri = _token_uri(key)
    statement = signed_statement(key, now())
    try:
        response = (post or requests.post)(
            uri, data={"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": statement},
            timeout=TOKEN_TIMEOUT_SECONDS, allow_redirects=False)
    except requests.RequestException as exc:
        raise ServiceAccountError(f"Could not reach Google to sign in the service account ({type(exc).__name__}).") from None
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code != 200 or not isinstance(body, dict) or not body.get("access_token"):
        reason = body.get("error_description") or body.get("error") if isinstance(body, dict) else None
        detail = f": {str(reason)[:200]}" if reason else ""
        raise ServiceAccountError(f"Google did not accept the service account key (HTTP {response.status_code}){detail}.")
    token = str(body["access_token"])
    lifetime = body.get("expires_in") if isinstance(body.get("expires_in"), (int, float)) else TOKEN_LIFETIME_SECONDS
    with _tokens_lock:
        _tokens[cache_key] = (token, now() + float(lifetime))
    return token


def forget_tokens() -> None:
    with _tokens_lock:
        _tokens.clear()


def account_email(credentials: dict, *, get=None) -> str | None:
    """The email address of the signed-in account, or None when Google does not say."""
    if not is_person(credentials):
        return credentials.get("client_email")
    token = access_token(credentials)
    try:
        response = (get or requests.get)("https://openidconnect.googleapis.com/v1/userinfo", timeout=10.0,
                                         headers={"Authorization": f"Bearer {token}"}, allow_redirects=False)
        email = response.json().get("email") if response.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None
    return email if isinstance(email, str) and email else None


def revoke(credentials: dict, *, post=None) -> None:
    """Ask Google to end a person's sign-in. Failing to reach Google is not an error:
    the sign-in file is deleted either way."""
    if not is_person(credentials):
        return
    try:
        (post or requests.post)("https://oauth2.googleapis.com/revoke", data={"token": credentials["refresh_token"]},
                                timeout=10.0, allow_redirects=False)
    except requests.RequestException:
        pass


def credentials(saved_key: str | None) -> dict:
    """What to sign in with: the saved service account key when there is one, else
    the Google sign-in made on the Keys tab."""
    if saved_key and saved_key.strip():
        return load_key(saved_key)
    from vvl import google_signin

    path = google_signin.saved_sign_in()
    if path is None:
        raise ServiceAccountError("Sign in with Google first (Keys tab).")
    return load_sign_in(path)

