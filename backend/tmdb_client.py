"""Async TMDB API client with graceful error handling and helper converters."""

from typing import Any, Dict, List, Optional
import httpx
from fastapi import HTTPException

from backend import config


def is_tmdb_configured() -> bool:
    return bool(config.TMDB_API_KEY)


def make_backdrop_url(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    if str(path).startswith("http"):
        return str(path)
    return f"{config.TMDB_IMG_ORIG}{path}"


def make_img_url(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    if str(path).startswith("http"):
        return str(path)
    return f"{config.TMDB_IMG_500}{path}"


def resolve_genre_names(genre_ids: Optional[List[int]]) -> List[str]:
    if not genre_ids:
        return []
    names: List[str] = []
    for gid in genre_ids:
        name = config.GENRE_ID_TO_NAME.get(int(gid))
        if name and name not in names:
            names.append(name)
    return names


async def tmdb_get(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Safe TMDB GET:
    - Missing key -> 503
    - Network errors -> 502
    - TMDB API errors -> 502 with detail
    """
    if not is_tmdb_configured():
        raise HTTPException(
            status_code=503,
            detail="TMDB_API_KEY is not configured. Set TMDB_API_KEY in .env to enable live TMDB requests.",
        )

    q = dict(params or {})
    q["api_key"] = config.TMDB_API_KEY

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(f"{config.TMDB_BASE}{path}", params=q)
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=502,
            detail=f"TMDB request error: {type(e).__name__} | {repr(e)}",
        )

    if r.status_code != 200:
        raise HTTPException(
            status_code=502, detail=f"TMDB error {r.status_code}: {r.text}"
        )

    return r.json()


async def tmdb_get_optional(
    path: str, params: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """Non-throwing TMDB GET that returns None on missing key or network/API errors."""
    if not is_tmdb_configured():
        return None
    try:
        return await tmdb_get(path, params)
    except Exception:
        return None


async def tmdb_search_movies(query: str, page: int = 1) -> Dict[str, Any]:
    return await tmdb_get(
        "/search/movie",
        {
            "query": query,
            "include_adult": "false",
            "language": "en-US",
            "page": page,
        },
    )


async def tmdb_search_first(query: str) -> Optional[dict]:
    data = await tmdb_get_optional(
        "/search/movie",
        {
            "query": query,
            "include_adult": "false",
            "language": "en-US",
            "page": 1,
        },
    )
    if not data:
        return None
    results = data.get("results", [])
    return results[0] if results else None


async def tmdb_movie_details_raw(movie_id: int) -> Optional[Dict[str, Any]]:
    return await tmdb_get_optional(
        f"/movie/{movie_id}",
        {"language": "en-US", "append_to_response": "videos"},
    )


def extract_best_trailer(raw_movie: Optional[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    """Pick the best official YouTube Trailer (or Teaser fallback) from TMDB videos."""
    if not raw_movie:
        return {"trailer_key": None, "trailer_url": None, "trailer_embed_url": None}
    videos = (raw_movie.get("videos") or {}).get("results") or []
    yt_videos = [v for v in videos if str(v.get("site", "")).lower() == "youtube" and v.get("key")]
    if not yt_videos:
        return {"trailer_key": None, "trailer_url": None, "trailer_embed_url": None}

    def _rank(v: Dict[str, Any]) -> tuple:
        vtype = str(v.get("type", "")).lower()
        official = 1 if v.get("official") else 0
        type_score = 3 if vtype == "trailer" else (2 if vtype == "teaser" else 1)
        return (type_score, official, str(v.get("published_at") or ""))

    best = max(yt_videos, key=_rank)
    key = str(best["key"]).strip()
    return {
        "trailer_key": key,
        "trailer_url": f"https://www.youtube.com/watch?v={key}",
        "trailer_embed_url": f"https://www.youtube.com/embed/{key}?autoplay=1&rel=0",
    }


async def tmdb_discover_movies(
    genre_ids: Optional[List[int]] = None,
    genre_mode: str = "or",
    language: Optional[str] = None,
    sort_by: str = "popularity.desc",
    min_vote_count: int = 50,
    max_release_date: Optional[str] = None,
    page: int = 1,
) -> List[Dict[str, Any]]:
    params: Dict[str, Any] = {
        "language": "en-US",
        "include_adult": "false",
        "sort_by": sort_by,
        "vote_count.gte": min_vote_count,
        "page": page,
    }
    if genre_ids:
        sep = "|" if genre_mode == "or" else ","
        params["with_genres"] = sep.join(str(int(g)) for g in genre_ids)
    if language and language != "all":
        params["with_original_language"] = language
    if max_release_date:
        params["release_date.lte"] = max_release_date

    data = await tmdb_get_optional("/discover/movie", params)
    if not data:
        return []
    return data.get("results", []) or []
