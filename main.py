"""CineMatch AI FastAPI Backend.

Preserves all original Movie Recommender endpoints (/health, /home, /tmdb/search,
/movie/id/{tmdb_id}, /recommend/genre, /recommend/tfidf, /movie/search) while
adding personalized recommendations, mood-based discovery, user authentication,
profile preferences, ratings, feedback, watch history, and watchlist persistence.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import config, database, recommender
from backend.routers import auth, profile, recommendations, watchlist
from backend.tmdb_client import (
    extract_best_trailer,
    is_tmdb_configured,
    make_backdrop_url,
    make_img_url,
    resolve_genre_names,
    tmdb_discover_movies,
    tmdb_get_optional,
    tmdb_movie_details_raw,
    tmdb_search_first,
    tmdb_search_movies,
)


# =========================
# LIFESPAN (DB + ML ARTIFACTS)
# =========================
@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.init_db()
    recommender.load_resources()
    yield


app = FastAPI(
    title="CineMatch AI API",
    version="4.0",
    description="Personalized & Mood-Based Movie Recommendation System",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount new modular routers
app.include_router(auth.router)
app.include_router(profile.router)
app.include_router(watchlist.router)
app.include_router(recommendations.router)


# =========================
# LEGACY / CORE MODELS (PRESERVED)
# =========================
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None
    overview: Optional[str] = None
    genres: List[str] = []
    language: Optional[str] = None


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = []
    original_language: Optional[str] = None
    vote_average: Optional[float] = None
    trailer_key: Optional[str] = None
    trailer_url: Optional[str] = None
    trailer_embed_url: Optional[str] = None


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


# =========================
# HELPERS
# =========================
async def tmdb_cards_from_results(
    results: List[dict], limit: int = 20
) -> List[TMDBMovieCard]:
    out: List[TMDBMovieCard] = []
    for m in (results or [])[:limit]:
        out.append(
            TMDBMovieCard(
                tmdb_id=int(m["id"]),
                title=m.get("title") or m.get("name") or "",
                poster_url=make_img_url(m.get("poster_path")),
                backdrop_url=make_backdrop_url(m.get("backdrop_path")),
                release_date=m.get("release_date"),
                vote_average=m.get("vote_average"),
                overview=m.get("overview"),
                genres=resolve_genre_names(m.get("genre_ids")),
                language=m.get("original_language"),
            )
        )
    return out


async def get_movie_details_safe(movie_id: int) -> TMDBMovieDetails:
    data = await tmdb_movie_details_raw(movie_id)
    if data:
        trailer = extract_best_trailer(data)
        return TMDBMovieDetails(
            tmdb_id=int(data["id"]),
            title=data.get("title") or "",
            overview=data.get("overview"),
            release_date=data.get("release_date"),
            poster_url=make_img_url(data.get("poster_path")),
            backdrop_url=make_backdrop_url(data.get("backdrop_path")),
            genres=data.get("genres", []) or [],
            original_language=data.get("original_language"),
            vote_average=data.get("vote_average"),
            trailer_key=trailer["trailer_key"],
            trailer_url=trailer["trailer_url"],
            trailer_embed_url=trailer["trailer_embed_url"],
        )

    local = recommender.get_local_movie_details(movie_id)
    if local:
        return TMDBMovieDetails(**local)

    raise HTTPException(
        status_code=404 if is_tmdb_configured() else 503,
        detail="Movie details unavailable (TMDB unconfigured/unreachable and not found locally).",
    )


async def attach_tmdb_card_by_title(title: str) -> Optional[TMDBMovieCard]:
    """Attach TMDB or local card metadata for a dataset title."""
    try:
        if is_tmdb_configured():
            m = await tmdb_search_first(title)
            if m:
                return TMDBMovieCard(
                    tmdb_id=int(m["id"]),
                    title=m.get("title") or title,
                    poster_url=make_img_url(m.get("poster_path")),
                    release_date=m.get("release_date"),
                    vote_average=m.get("vote_average"),
                    overview=m.get("overview"),
                    genres=resolve_genre_names(m.get("genre_ids")),
                    language=m.get("original_language"),
                )
        idx = recommender.TITLE_TO_IDX.get(recommender.norm_title(title))
        if idx is not None:
            c = recommender._local_row_to_card_dict(idx)
            return TMDBMovieCard(**c)
        return None
    except Exception:
        return None


# =========================
# PRESERVED CORE ROUTES
# =========================
@app.get("/", include_in_schema=False)
def root_ui():
    ui_path = os.path.join(config.BASE_DIR, "frontend", "static", "index.html")
    if os.path.exists(ui_path):
        return FileResponse(ui_path, headers={"Cache-Control": "no-store"})
    return {"app": "CineMatch AI", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "app": "CineMatch AI",
        "tmdb_configured": is_tmdb_configured(),
        "dataset_movies": int(len(recommender.df)) if recommender.df is not None else 0,
    }


@app.get("/home", response_model=List[TMDBMovieCard])
async def home(
    category: str = Query("popular"),
    limit: int = Query(24, ge=1, le=50),
):
    if category not in {"trending", "popular", "top_rated", "upcoming", "now_playing"}:
        raise HTTPException(status_code=400, detail="Invalid category")

    if is_tmdb_configured():
        path = "/trending/movie/day" if category == "trending" else f"/movie/{category}"
        data = await tmdb_get_optional(path, {"language": "en-US", "page": 1})
        if data and data.get("results"):
            return await tmdb_cards_from_results(data["results"], limit=limit)

    # Graceful local fallback
    local_cards = recommender.home_local_movies(category=category, limit=limit)
    return [TMDBMovieCard(**c) for c in local_cards]


@app.get("/tmdb/search")
async def tmdb_search(
    query: str = Query(..., min_length=1),
    page: int = Query(1, ge=1, le=10),
):
    if is_tmdb_configured():
        try:
            return await tmdb_search_movies(query=query, page=page)
        except HTTPException:
            pass

    # Local fallback returning raw TMDB-compatible shape
    local = recommender.search_local_movies(query=query, limit=24)
    return {
        "page": page,
        "results": [
            {
                "id": c["tmdb_id"],
                "title": c["title"],
                "poster_path": None,
                "poster_url": c["poster_url"],
                "release_date": c["release_date"],
                "vote_average": c["vote_average"],
                "overview": c["overview"],
                "original_language": c["language"],
            }
            for c in local
        ],
    }


@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details_route(tmdb_id: int):
    return await get_movie_details_safe(tmdb_id)


@app.get("/movie/id/{tmdb_id}/trailer")
async def movie_trailer_route(tmdb_id: int):
    data = await tmdb_movie_details_raw(tmdb_id)
    trailer = extract_best_trailer(data)
    return {"tmdb_id": tmdb_id, **trailer}


@app.get("/recommend/genre", response_model=List[TMDBMovieCard])
async def recommend_genre(
    tmdb_id: int = Query(...),
    limit: int = Query(18, ge=1, le=50),
):
    details = await get_movie_details_safe(tmdb_id)
    if not details.genres:
        return []

    genre_id = details.genres[0].get("id")
    if is_tmdb_configured() and genre_id:
        results = await tmdb_discover_movies(
            genre_ids=[int(genre_id)],
            sort_by="popularity.desc",
            min_vote_count=50,
            page=1,
        )
        if results:
            cards = await tmdb_cards_from_results(results, limit=limit)
            return [c for c in cards if c.tmdb_id != tmdb_id]

    # Local fallback by first genre
    genre_name = details.genres[0].get("name", "")
    recommender.ensure_loaded()
    assert recommender.df is not None
    matches: List[Tuple[float, int]] = []
    for idx, gset in enumerate(recommender.DF_GENRE_SETS):
        if genre_name in gset and recommender.DF_TMDB_IDS[idx] != tmdb_id:
            if recommender.DF_VOTE_COUNTS[idx] >= 30:
                matches.append((float(recommender.DF_POPULARITY[idx]), idx))
    matches.sort(key=lambda x: -x[0])
    return [TMDBMovieCard(**recommender._local_row_to_card_dict(idx)) for _, idx in matches[:limit]]


@app.get("/recommend/tfidf")
async def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
):
    recs = recommender.tfidf_recommend_titles(title, top_n=top_n)
    return [{"title": t, "score": s} for t, s in recs]


@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    details: Optional[TMDBMovieDetails] = None
    if is_tmdb_configured():
        best = await tmdb_search_first(query)
        if best:
            details = await get_movie_details_safe(int(best["id"]))

    if details is None:
        local_matches = recommender.search_local_movies(query, limit=1)
        if not local_matches:
            raise HTTPException(
                status_code=404, detail=f"No movie found for query: {query}"
            )
        details = await get_movie_details_safe(local_matches[0]["tmdb_id"])

    recs: List[Tuple[str, float]] = []
    try:
        recs = recommender.tfidf_recommend_titles(
            details.title, top_n=tfidf_top_n, tmdb_id=details.tmdb_id
        )
    except Exception:
        try:
            recs = recommender.tfidf_recommend_titles(query, top_n=tfidf_top_n)
        except Exception:
            recs = []

    cards = await asyncio.gather(*[attach_tmdb_card_by_title(t) for t, _ in recs])
    tfidf_items = [
        TFIDFRecItem(title=t, score=s, tmdb=c) for (t, s), c in zip(recs, cards)
    ]

    genre_recs = await recommend_genre(tmdb_id=details.tmdb_id, limit=genre_limit)

    return SearchBundleResponse(
        query=query,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=genre_recs,
    )
