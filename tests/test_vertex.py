"""Google Vertex AI with a service account: vvl/google_auth.py and vvl/engines/vertex.py.

The test key is made here, in memory, every run. No key material is kept in the repository.
"""

import base64
import hashlib
import json
import random
from types import SimpleNamespace

import httpx
import pytest

from vvl import google_auth
from vvl.engines import vertex
from vvl.engines.base import EngineError, ModelRef, OCRRequest


def _is_prime(n, rounds=24):
    if n % 2 == 0:
        return n == 2
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    rng = random.Random(n)
    for _ in range(rounds):
        x = pow(rng.randrange(2, n - 1), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _prime(bits, rng):
    while True:
        candidate = rng.getrandbits(bits) | (3 << (bits - 2)) | 1      # top two bits set: p*q is a full 2048 bits
        if all(candidate % p for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31)) and _is_prime(candidate):
            return candidate


def _der(tag, content):
    size = len(content)
    head = bytes([size]) if size < 0x80 else bytes([0x80 | ((size.bit_length() + 7) // 8)]) + size.to_bytes((size.bit_length() + 7) // 8, "big")
    return bytes([tag]) + head + content


def _int(value):
    raw = value.to_bytes(value.bit_length() // 8 + 1, "big")
    return _der(0x02, raw)


@pytest.fixture(scope="module")
def key():
    rng = random.Random(20261214)
    e = 65537
    while True:
        p, q = _prime(1024, rng), _prime(1024, rng)
        phi = (p - 1) * (q - 1)
        if p != q and phi % e:
            break
    n, d = p * q, pow(e, -1, phi)
    rsa = _der(0x30, _int(0) + _int(n) + _int(e) + _int(d) + _int(p) + _int(q)
               + _int(d % (p - 1)) + _int(d % (q - 1)) + _int(pow(q, -1, p)))
    algorithm = _der(0x30, _der(0x06, bytes.fromhex("2a864886f70d010101")) + _der(0x05, b""))
    pkcs8 = _der(0x30, _int(0) + algorithm + _der(0x04, rsa))
    body = base64.b64encode(pkcs8).decode()
    pem = "-----BEGIN PRIVATE KEY-----\n" + "\n".join(body[i:i + 64] for i in range(0, len(body), 64)) + "\n-----END PRIVATE KEY-----\n"
    return {"account": {"type": "service_account", "project_id": "my-project", "private_key_id": "kid123",
                        "private_key": pem, "client_email": "vvl@my-project.iam.gserviceaccount.com",
                        "token_uri": "https://oauth2.googleapis.com/token"},
            "public": (n, e)}


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def test_the_signed_statement_verifies_with_the_public_key(key):
    statement = google_auth.signed_statement(key["account"], now=1_800_000_000)
    header, claims, signature = statement.split(".")
    assert json.loads(_unb64(header)) == {"alg": "RS256", "typ": "JWT", "kid": "kid123"}
    assert json.loads(_unb64(claims)) == {
        "iss": "vvl@my-project.iam.gserviceaccount.com", "scope": "https://www.googleapis.com/auth/cloud-platform",
        "aud": "https://oauth2.googleapis.com/token", "iat": 1_800_000_000, "exp": 1_800_003_600}
    n, e = key["public"]
    opened = pow(int.from_bytes(_unb64(signature), "big"), e, n).to_bytes(256, "big")
    digest = hashlib.sha256(f"{header}.{claims}".encode()).digest()
    assert opened.startswith(b"\x00\x01\xff\xff") and opened.endswith(bytes.fromhex("3031300d060960864801650304020105000420") + digest)


def test_load_key_from_text_from_a_file_and_bad_values(key, tmp_path):
    text = json.dumps(key["account"])
    assert google_auth.load_key(text)["client_email"].startswith("vvl@")
    assert google_auth.load_key(text.replace("\\n", "\n"))["private_key"].startswith("-----BEGIN")   # pasted with real line breaks
    path = tmp_path / "key.json"
    path.write_text(json.dumps(key["account"], indent=2))
    assert google_auth.load_key(str(path))["project_id"] == "my-project"
    for bad, words in [("", "No service account key"), (str(tmp_path / "missing.json"), "could not be read"),
                       ("{not json", "not valid JSON"), ('{"type": "authorized_user"}', "not a service account key"),
                       ('{"type": "service_account", "client_email": "a@b"}', "no private_key")]:
        with pytest.raises(google_auth.ServiceAccountError, match=words):
            google_auth.load_key(bad)
    with pytest.raises(google_auth.ServiceAccountError, match="could not be read"):
        google_auth.signed_statement(dict(key["account"], private_key="-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----"))


def test_the_token_is_fetched_once_and_never_sent_elsewhere(key):
    google_auth.forget_tokens()
    calls = []
    clock = {"now": 1_800_000_000.0}

    def post(url, data=None, **kwargs):
        calls.append((url, data))
        return SimpleNamespace(status_code=200, json=lambda: {"access_token": f"token-{len(calls)}", "expires_in": 3600})

    now = lambda: clock["now"]  # noqa: E731
    assert google_auth.access_token(key["account"], post=post, now=now) == "token-1"
    assert google_auth.access_token(key["account"], post=post, now=now) == "token-1"
    assert calls[0][0] == "https://oauth2.googleapis.com/token"
    assert calls[0][1]["grant_type"] == "urn:ietf:params:oauth:grant-type:jwt-bearer" and calls[0][1]["assertion"].count(".") == 2
    assert "PRIVATE KEY" not in json.dumps(calls[0][1])
    clock["now"] += 3400            # inside the last five minutes: a new one is fetched
    assert google_auth.access_token(key["account"], post=post, now=now) == "token-2"

    google_auth.forget_tokens()
    refused = lambda url, **kw: SimpleNamespace(status_code=400, json=lambda: {"error": "invalid_grant", "error_description": "Invalid JWT Signature."})  # noqa: E731
    with pytest.raises(google_auth.ServiceAccountError, match="did not accept the service account key.*Invalid JWT Signature"):
        google_auth.access_token(key["account"], post=refused, now=now)
    with pytest.raises(google_auth.ServiceAccountError, match="not Google's"):
        google_auth.access_token(dict(key["account"], token_uri="https://evil.example/token"), post=post, now=now)
    google_auth.forget_tokens()


def test_the_engine_calls_the_project_with_a_bearer_token(key, tmp_path):
    seen = []

    def transport(request):
        seen.append(request)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                                         "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1}})

    def make(token):
        return vertex.VertexEngine(
            ModelRef("api:vertex:gemini-x", "api", "gemini-x", provider="vertex"), project="my-project", key=key["account"],
            token=token, base_url="https://aiplatform.googleapis.com/v1", settings={}, item=None,
            client=httpx.Client(transport=httpx.MockTransport(transport)), sleep=lambda s: None)

    image = tmp_path / "x.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 16)
    request = OCRRequest(image_path=str(image), prompt_text="read", prompt_key="k", thinking_level="")
    assert make(lambda k: "tok-abc").ocr(request).text == "ok"
    sent = seen[0]
    assert str(sent.url) == ("https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/"
                             "publishers/google/models/gemini-x:generateContent")
    assert sent.headers["Authorization"] == "Bearer tok-abc" and "x-goog-api-key" not in sent.headers
    assert json.loads(sent.content)["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}

    def no_token(k):
        raise google_auth.ServiceAccountError("Google did not accept the service account key (HTTP 400).")

    with pytest.raises(EngineError, match="did not accept the service account key") as caught:
        make(no_token).ocr(request)
    assert caught.value.code == "UPSTREAM_AUTH_FAILED" and len(seen) == 1


def test_not_set_up_and_the_registry_entry(key, tmp_path):
    from vvl.engines.base import ResolveContext
    from vvl.registry import loader
    from vvl.secrets.store import SecretStore

    spec = loader.find_provider("vertex")
    assert spec.field_names() == ["project_id", "service_account_key"] and [f.secret for f in spec.fields] == [False, True]
    store = SecretStore(tmp_path / "PRIVATE.yaml")
    context = ResolveContext(providers=loader.load_providers(), secrets=store)
    ref = ModelRef("api:vertex:gemini-x", "api", "gemini-x", provider="vertex")
    assert vertex.availability(ref, context) == (False, vertex.REASON_NOT_SET)
    store.set_fields("vertex", {"project_id": "my-project", "service_account_key": json.dumps(key["account"])}, spec.field_names())
    assert vertex.availability(ref, context) == (True, None)
    engine = vertex.create(ref, context)
    assert engine._project == "my-project" and engine.service == "Google Vertex AI"


def test_keys_routes_show_the_project_id_and_never_the_key(client, auth, key):
    put = client.put("/v1/keys/vertex", headers=auth, json={"fields": {
        "project_id": "my-project", "service_account_key": json.dumps(key["account"])}})
    assert put.status_code == 200
    listed = client.get("/v1/providers", headers=auth)
    entry = next(p for p in listed.get_json()["providers"] if p["id"] == "vertex")
    fields = {f["name"]: f for f in entry["fields"]}
    assert entry["configured"] is True
    assert fields["project_id"]["masked"] == "my-project" and fields["project_id"]["secret"] is False
    assert fields["service_account_key"]["secret"] is True
    text = listed.get_data(as_text=True)
    assert "PRIVATE KEY" not in text and key["account"]["private_key"][40:80] not in text
    # With only the project ID saved (no key, not signed in), its models cannot run.
    client.put("/v1/keys/vertex", headers=auth, json={"fields": {"service_account_key": ""}})
    models = client.get("/v1/models", headers=auth).get_json()
    vertex_entry = next(p for p in models["api"]["providers"] if p["id"] == "vertex")
    assert vertex_entry["runnable"] is False and vertex_entry["unavailable_reason"] == vertex.REASON_NOT_SET


# ------------------------------------------------------- signing in with Google --

SIGN_IN = {"type": "authorized_user", "client_id": "cid.apps.googleusercontent.com", "client_secret": "csecret",
           "refresh_token": "refresh-abc"}

FAKE_TOOL = """#!{python}
import json, os, sys, time
assert sys.argv[1:4] == ["auth", "application-default", "login"], sys.argv
assert os.environ["CLOUDSDK_CORE_DISABLE_USAGE_REPORTING"] == "true"
print("Your browser has been opened to visit:\\n\\n    https://accounts.google.com/o/oauth2/auth?client_id=x&scope=cloud-platform\\n", flush=True)
mode = os.environ.get("FAKE_GCLOUD", "ok")
if mode == "wait":
    time.sleep(60)
if mode == "fail":
    print("ERROR: (gcloud.auth.application-default.login) access_denied", flush=True)
    sys.exit(1)
with open(os.path.join(os.environ["CLOUDSDK_CONFIG"], "application_default_credentials.json"), "w") as out:
    json.dump({sign_in}, out)
"""


@pytest.fixture
def signin(tmp_path, monkeypatch):
    import os
    import sys

    from vvl import google_signin
    from vvl.jobs import JobManager

    if os.name == "nt":
        pytest.skip("the fake sign-in tool is a POSIX script")
    tool = tmp_path / "gcloud"
    tool.write_text(FAKE_TOOL.format(python=sys.executable, sign_in=json.dumps(SIGN_IN)))
    tool.chmod(0o755)
    manager = google_signin.GoogleSignIn(JobManager(), which=lambda name: str(tool))
    monkeypatch.setattr(manager, "account", lambda: "me@example.org")
    return manager


def _wait(manager, state, seconds=10.0):
    import time

    end = time.time() + seconds
    while time.time() < end:
        if manager.state()["login"]["state"] == state:
            return manager.state()
        time.sleep(0.05)
    raise AssertionError(manager.state())


def test_sign_in_through_the_tool(signin, monkeypatch):
    from vvl import google_signin

    assert signin.state()["tool"] == {"installed": True, "source": "system", "version": None, "can_download": True,
                                      "download_bytes": signin.state()["tool"]["download_bytes"], "job": None}
    assert signin.state()["signed_in"] is False
    monkeypatch.setenv("FAKE_GCLOUD", "wait")
    assert signin.start_login()["state"] == "waiting"
    state = _wait(signin, "waiting")
    for _ in range(100):                      # the address appears once the tool has printed it
        if signin.state()["login"]["url"]:
            break
        __import__("time").sleep(0.05)
    assert signin.state()["login"]["url"].startswith("https://accounts.google.com/o/oauth2/auth")
    signin.cancel_login()
    assert _wait(signin, "idle")["signed_in"] is False

    monkeypatch.setenv("FAKE_GCLOUD", "fail")
    signin.start_login()
    failed = _wait(signin, "error")
    assert "access_denied" in failed["login"]["message"] and "accounts.google.com" not in failed["login"]["message"]

    monkeypatch.setenv("FAKE_GCLOUD", "ok")
    signin.start_login()
    done = _wait(signin, "done")
    assert done["signed_in"] is True and done["from_app"] is True and done["account"] == "me@example.org"
    assert google_signin.saved_sign_in() == google_signin.sign_in_file()
    assert google_auth.load_sign_in(google_signin.sign_in_file()) == SIGN_IN

    revoked = []
    monkeypatch.setattr(google_auth, "revoke", lambda credentials, **kw: revoked.append(credentials["refresh_token"]))
    signin.sign_out()
    assert revoked == ["refresh-abc"] and signin.state()["signed_in"] is False and not google_signin.sign_in_file().exists()


def test_a_person_sign_in_is_renewed_and_names_the_project(tmp_path):
    google_auth.forget_tokens()
    calls = []

    def post(url, data=None, **kwargs):
        calls.append((url, data))
        return SimpleNamespace(status_code=200, json=lambda: {"access_token": "user-token", "expires_in": 3599})

    assert google_auth.is_person(SIGN_IN)
    assert google_auth.access_token(SIGN_IN, post=post) == "user-token"
    assert google_auth.access_token(SIGN_IN, post=post) == "user-token" and len(calls) == 1
    assert calls[0] == ("https://oauth2.googleapis.com/token", {
        "grant_type": "refresh_token", "client_id": "cid.apps.googleusercontent.com", "client_secret": "csecret",
        "refresh_token": "refresh-abc"})
    google_auth.forget_tokens()
    ended = lambda url, **kw: SimpleNamespace(status_code=400, json=lambda: {"error": "invalid_grant"})  # noqa: E731
    with pytest.raises(google_auth.ServiceAccountError, match="has ended. Sign in again"):
        google_auth.access_token(SIGN_IN, post=ended)
    google_auth.forget_tokens()

    seen = []

    def transport(request):
        seen.append(request)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]})

    engine = vertex.VertexEngine(
        ModelRef("api:vertex:gemini-x", "api", "gemini-x", provider="vertex"), project="my-project", key=SIGN_IN,
        token=lambda k: "user-token", base_url="https://aiplatform.googleapis.com/v1", settings={}, item=None,
        client=httpx.Client(transport=httpx.MockTransport(transport)), sleep=lambda s: None)
    image = tmp_path / "x.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 16)
    engine.ocr(OCRRequest(image_path=str(image), prompt_text="read", prompt_key="k", thinking_level=""))
    assert seen[0].headers["x-goog-user-project"] == "my-project" and seen[0].headers["Authorization"] == "Bearer user-token"


def test_ready_needs_a_project_and_a_sign_in(tmp_path, monkeypatch):
    from vvl import google_signin

    assert vertex.ready("my-project", None) is False and vertex.ready(None, "{}") is False
    assert vertex.ready("my-project", "/some/key.json") is True
    google_signin.config_dir().mkdir(parents=True)
    google_signin.sign_in_file().write_text(json.dumps(SIGN_IN))
    assert vertex.ready("my-project", None) is True
    assert google_auth.credentials(None) == SIGN_IN
    google_signin.sign_in_file().unlink()
    with pytest.raises(google_auth.ServiceAccountError, match="Sign in with Google first"):
        google_auth.credentials("")


def test_the_pinned_tool_downloads_are_complete():
    from vvl import google_signin

    lock = google_signin.load_lock()
    assert set(lock["assets"]) == {"linux-x86_64", "darwin-arm", "windows-x86_64"}
    for asset in lock["assets"].values():
        assert lock["cli_version"] in asset["file"] and len(asset["sha256"]) == 64 and asset["size_bytes"] > 10_000_000
    assert lock["base_url"].startswith("https://dl.google.com/")
