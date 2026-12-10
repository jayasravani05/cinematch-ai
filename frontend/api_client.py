"""HTTP API client for communicating with the CineMatch AI FastAPI backend."""

import os
from typing import Any, Dict, Optional, Tuple
import requests
import streamlit as st

DEFAULT_API_BASE = (
    os.getenv("CINEMATCH_API_BASE")
    or os.getenv("API_BASE")
    or "http://127.0.0.1:8000"
)

# Dedicated session that ignores system HTTP_PROXY/HTTPS_PROXY for localhost calls
_LOCAL_SESSION = requests.Session()
_LOCAL_SESSION.trust_env = False


def get_api_base() -> str:
    return st.session_state.get("api_base", DEFAULT_API_BASE).rstrip("/")


def _auth_headers() -> Dict[str, str]:
    token = st.session_state.get("auth_token")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _extract_error(resp: requests.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:250]}"


@st.cache_data(ttl=30, show_spinner=False)
def api_get_cached(base_url: str, path: str, params_items: tuple) -> Tuple[Any, Optional[str]]:
    params = dict(params_items) if params_items else None
    try:
        r = _LOCAL_SESSION.get(f"{base_url}{path}", params=params, timeout=25)
        if r.status_code >= 400:
            return None, _extract_error(r)
        return r.json(), None
    except Exception as e:
        return None, f"Request failed: {e}"


def api_get(
    path: str,
    params: Optional[Dict[str, Any]] = None,
    use_cache: bool = False,
) -> Tuple[Any, Optional[str]]:
    base = get_api_base()
    if use_cache and not st.session_state.get("auth_token"):
        items = tuple(sorted((params or {}).items()))
        return api_get_cached(base, path, items)

    try:
        r = _LOCAL_SESSION.get(
            f"{base}{path}",
            params=params,
            headers=_auth_headers(),
            timeout=25,
        )
        if r.status_code >= 400:
            return None, _extract_error(r)
        return r.json(), None
    except Exception as e:
        return None, f"Request failed: {e}"


def api_request(
    method: str,
    path: str,
    json_body: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optional[str]]:
    base = get_api_base()
    try:
        r = _LOCAL_SESSION.request(
            method=method.upper(),
            url=f"{base}{path}",
            json=json_body,
            params=params,
            headers=_auth_headers(),
            timeout=25,
        )
        if r.status_code >= 400:
            return None, _extract_error(r)
        return r.json(), None
    except Exception as e:
        return None, f"Request failed: {e}"
