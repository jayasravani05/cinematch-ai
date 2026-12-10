"""Watchlist management routes."""

from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from backend import database
from backend.routers.profile import _enrich_movie_metadata
from backend.schemas import WatchlistAddRequest, WatchlistStatusRequest
from backend.security import get_current_user

router = APIRouter(prefix="/watchlist", tags=["Watchlist"])


@router.get("")
def get_watchlist(
    status_filter: Optional[str] = Query(None, alias="status"),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    if status_filter is not None and status_filter not in {"planned", "watched"}:
        raise HTTPException(status_code=400, detail="Status must be 'planned' or 'watched'.")
    return database.list_watchlist(current_user["id"], status_filter=status_filter)


@router.post("")
async def add_watchlist_item(
    payload: WatchlistAddRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    poster_url, genres, language = await _enrich_movie_metadata(payload)
    item = database.add_to_watchlist(
        user_id=current_user["id"],
        tmdb_id=payload.tmdb_id,
        title=payload.title,
        poster_url=poster_url,
        release_date=payload.release_date,
        vote_average=payload.vote_average,
        genres=genres,
        language=language,
    )
    return {"status": "ok", "item": item}


@router.patch("/{tmdb_id}")
def update_watchlist_status(
    tmdb_id: int,
    payload: WatchlistStatusRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    item = database.mark_watchlist_watched(
        user_id=current_user["id"],
        tmdb_id=tmdb_id,
        watched=payload.watched,
    )
    if not item:
        raise HTTPException(status_code=404, detail="Movie not found in your watchlist.")
    return {"status": "ok", "item": item}


@router.delete("/{tmdb_id}")
def delete_watchlist_item(
    tmdb_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    removed = database.remove_from_watchlist(current_user["id"], tmdb_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Movie not found in your watchlist.")
    return {"status": "ok", "removed": True}
