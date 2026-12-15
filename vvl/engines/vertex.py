"""`api:vertex:<model>`: Gemini on Vertex AI, signed in with the user's own service account.

The same engine as `api:gemini:<model>` (vvl/engines/gemini.py): the request and
the reply are the same generateContent shapes. Two things differ:

    address   {base_url}/projects/<project>/locations/<location>/publishers/google/models/<model>:generateContent
    sign-in   `Authorization: Bearer <access token>`; the token comes from the Google
              sign-in made on the Keys tab (vvl/google_signin.py) or from a saved
              service account key, and lasts about an hour (vvl/google_auth.py)

Calls are billed to the Google Cloud project saved with the key. The location is
`global`, which serves the whole Gemini family (the same advice as the
VoucherVisionGO guide).
"""

from __future__ import annotations

from vvl import google_auth
from vvl.engines import direct, gemini
from vvl.engines.base import EngineError, ModelNotAvailable, ModelRef, ResolveContext

KIND = "vertex"
SERVICE = "Google Vertex AI"
LOCATION = "global"
PROJECT_FIELD = "project_id"
KEY_FIELD = "service_account_key"
REASON_NOT_SET = "Add your Google Cloud project ID and sign in with Google first (Keys tab)."


def saved(provider_id: str, context: ResolveContext) -> tuple[str | None, str | None]:
    """(project id, service account key as saved) from the credentials file."""
    store = getattr(context, "secrets", None)
    if store is None:
        return None, None
    try:
        return (store.get_value(provider_id, PROJECT_FIELD) or None, store.get_value(provider_id, KEY_FIELD) or None)
    except Exception:  # noqa: BLE001 - an unreadable credentials file means "not set"
        return None, None


def model_url(base_url: str, project: str, name: str, location: str = LOCATION) -> str:
    return f"{base_url.rstrip('/')}/projects/{project}/locations/{location}/publishers/google/models/{name}:generateContent"


class VertexEngine(gemini.GeminiEngine):
    service = SERVICE

    def __init__(self, ref: ModelRef, *, project: str, key: dict, token=google_auth.access_token, **kwargs):
        super().__init__(ref, api_key="", **kwargs)
        self._project = project
        self._key = key
        self._token = token

    def _target(self) -> tuple[str, dict]:
        try:
            token = self._token(self._key)
        except google_auth.ServiceAccountError as exc:
            error = EngineError(str(exc), code="UPSTREAM_AUTH_FAILED", status=502)
            error.upstream_status = None
            raise error from None
        headers = {"Authorization": f"Bearer {token}"}
        if google_auth.is_person(self._key):
            # A person's sign-in belongs to no project, so the call says which project to count it against.
            headers["x-goog-user-project"] = self._project
        return model_url(self._base_url, self._project, self.name), headers

    def _denied(self, status: int, text: str) -> str:
        if "billing" in text:
            return f"Billing is not enabled on the Google Cloud project {self._project}."
        if "has not been used" in text or "is disabled" in text or "not enabled" in text:
            return f"The Vertex AI API is not enabled on the Google Cloud project {self._project}."
        return (f"Google refused the call for project {self._project}. Check that the signed-in account has the "
                "Vertex AI User role on that project, and that the project ID is right.")


def ready(project: str | None, key_text: str | None) -> bool:
    """A project ID, and something to sign in with (a saved key, or the Google sign-in)."""
    from vvl import google_signin

    return bool(project) and bool(key_text or google_signin.saved_sign_in())


def availability(ref: ModelRef, context: ResolveContext) -> tuple[bool, str | None]:
    project, key = saved(ref.provider, context)
    return (True, None) if ready(project, key) else (False, REASON_NOT_SET)


def create(ref: ModelRef, context: ResolveContext) -> VertexEngine:
    spec = direct._spec(ref, context)
    project, key_text = saved(ref.provider, context)
    if not ready(project, key_text) or spec is None:
        raise ModelNotAvailable(ref.model_id, REASON_NOT_SET)
    try:
        key = google_auth.credentials(key_text)
    except google_auth.ServiceAccountError as exc:
        raise ModelNotAvailable(ref.model_id, str(exc)) from None
    item = gemini.known(ref.name)
    return VertexEngine(ref, project=project, key=key, base_url=spec.base_url, settings=getattr(context, "settings", None),
                        item=item, price=direct.list_price(spec, ref.name, (item or {}).get("displayName")))
