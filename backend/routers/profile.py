"""User profile, preferences, ratings, feedback, and watch history routes."""

from typing import Any, Dict, List, Optional, Tuple
from fastapi import APIRouter, Depends, HTTPException

from backend import config, database, recommender
from backend.schemas import (
    FeedbackRequest,
    MoviePayloadBase,
    PreferencesResponse,
    PreferencesUpdateRequest,
    RatingRequest,
    WatchHistoryRequest,
)
from backend.security import get_current_user
from backend.tmdb_client import make_img_url, tmdb_movie_details_raw

router = APIRouter(tags=["Profile & Interactions"])


async def _enrich_movie_metadata(
    payload: MoviePayloadBase,
) -> Tuple[Optional[str], List[str], Optional[str]]:
    """Fill missing poster_url, genres, or language from local index or TMDB."""
    poster_url = payload.poster_url
    genres = [config.normalize_genre_name(g) for g in payload.genres if config.normalize_genre_name(g)]
    language = payload.language

    if not genres or not language or not poster_url:
        local = recommender.get_local_movie_details(payload.tmdb_id)
        if local:
            if not poster_url:
                poster_url = local.get("poster_url")
            if not genres:
                genres = [g["name"] for g in local.get("genres", []) if g.get("name")]
            if not language:
                language = local.get("original_language")

    if not genres or not language or not poster_url:
        raw = await tmdb_movie_details_raw(payload.tmdb_id)
        if raw:
            if not poster_url:
                poster_url = make_img_url(raw.get("poster_path"))
            if not genres:
                genres = [g["name"] for g in raw.get("genres", []) if g.get("name")]
            if not language:
                language = raw.get("original_language")

    return poster_url, genres, language or "en"


@router.get("/profile")
def get_profile(current_user: Dict[str, Any] = Depends(get_current_user)):
    bundle = database.get_user_interaction_bundle(current_user["id"])
    return {
        "user": {
            "id": current_user["id"],
            "username": current_user["username"],
            "email": current_user["email"],
            "display_name": current_user["display_name"],
            "created_at": current_user["created_at"],
        },
        **bundle,
    }


@router.put("/profile/preferences", response_model=PreferencesResponse)
@router.post("/profile/preferences", response_model=PreferencesResponse)
def update_user_preferences(
    payload: PreferencesUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    fav_genres = None
    if payload.favourite_genres is not None:
        fav_genres = [
            config.normalize_genre_name(g)
            for g in payload.favourite_genres
            if config.normalize_genre_name(g)
        ]
    pref_langs = None
    if payload.preferred_languages is not None:
        pref_langs = [str(l).strip().lower() for l in payload.preferred_languages if str(l).strip()]

    updated = database.update_preferences(
        user_id=current_user["id"],
        favourite_genres=fav_genres,
        preferred_languages=pref_langs,
        display_name=payload.display_name,
    )
    return PreferencesResponse(**updated)


@router.get("/ratings")
def get_ratings(current_user: Dict[str, Any] = Depends(get_current_user)):
    return database.list_ratings(current_user["id"])


@router.post("/ratings")
async def submit_rating(
    payload: RatingRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    poster_url, genres, language = await _enrich_movie_metadata(payload)
    record = database.upsert_rating(
        user_id=current_user["id"],
        tmdb_id=payload.tmdb_id,
        title=payload.title,
        rating=payload.rating,
        poster_url=poster_url,
        genres=genres,
        language=language,
    )
    return {"status": "ok", "rating": record}


@router.get("/feedback")
def get_feedback(current_user: Dict[str, Any] = Depends(get_current_user)):
    return database.list_feedback(current_user["id"])


@router.post("/feedback")
async def submit_feedback(
    payload: FeedbackRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    poster_url, genres, language = await _enrich_movie_metadata(payload)
    record = database.upsert_feedback(
        user_id=current_user["id"],
        tmdb_id=payload.tmdb_id,
        title=payload.title,
        feedback=payload.feedback,
        poster_url=poster_url,
        genres=genres,
        language=language,
    )
    return {"status": "ok", "feedback": record}


@router.delete("/feedback/{tmdb_id}")
def clear_feedback(
    tmdb_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    deleted = database.delete_feedback(current_user["id"], tmdb_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Feedback entry not found.")
    return {"status": "ok", "deleted": True}


@router.get("/history")
def get_watch_history(current_user: Dict[str, Any] = Depends(get_current_user)):
    return database.list_watch_history(current_user["id"])


@router.post("/history")
async def add_watch_history(
    payload: WatchHistoryRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    poster_url, genres, language = await _enrich_movie_metadata(payload)
    record = database.record_watch_history(
        user_id=current_user["id"],
        tmdb_id=payload.tmdb_id,
        title=payload.title,
        poster_url=poster_url,
        genres=genres,
        language=language,
    )
    return {"status": "ok", "history": record}
