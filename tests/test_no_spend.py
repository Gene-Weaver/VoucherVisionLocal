"""The test suite can never spend money: no real key, and no connection off this computer."""

import socket

import httpx
import pytest
import requests

from conftest import REPO, OutsideConnection
from vvl import paths
from vvl.secrets.store import SecretStore


def test_credentials_are_a_scratch_file_with_no_keys():
    assert paths.private_path().resolve() != (REPO / "PRIVATE.yaml").resolve()
    store = SecretStore()
    for provider in ("openai", "openrouter", "gemini", "anthropic", "huggingface"):
        assert not store.get_value(provider, "api_key")


def test_outside_connections_fail():
    with pytest.raises(OutsideConnection):
        socket.create_connection(("192.0.2.1", 443), timeout=1)
    with pytest.raises(OutsideConnection):
        requests.get("https://192.0.2.1/v1/models", timeout=1)
    with pytest.raises(OutsideConnection):
        httpx.get("https://192.0.2.1/v1/chat/completions", timeout=1)
