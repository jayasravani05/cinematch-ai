"""Personalized & mood-based recommendation routes + metadata options."""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Query

from backend import config, database, recommender
from backend.schemas import (
    MoodInfo,
    MoodRecommendationsResponse,
    PersonalizedRecommendationsResponse,
)
from backend.security import get_current_user, get_optional_user

router = APIRouter(tags=["Recommendations"])


@router.get("/meta/options")
def get_meta_options():
    return {
        "genres": config.ALL_GENRES,
        "languages": [
            {"code": code, "name": name} for code, name in config.LANGUAGE_OPTIONS.items()
        ],
        "moods": [
            {
                "key": m["key"],
                "label": m["label"],
                "emoji": m["emoji"],
                "tagline": m["tagline"],
                "genres": m.get("display_genres", m["genres"]),
            }
            for m in config.MOOD_CONFIG.values()
        ],
    }


@router.get("/moods", response_model=List[MoodInfo])
def list_moods():
    return [
        MoodInfo(
            key=m["key"],
            label=m["label"],
            emoji=m["emoji"],
            tagline=m["tagline"],
            genres=m.get("display_genres", m["genres"]),
        )
        for m in config.MOOD_CONFIG.values()
    ]


@router.get("/recommend/personalized", response_model=PersonalizedRecommendationsResponse)
async def personalized_recommendations(
    limit: int = Query(24, ge=1, le=50),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    bundle = database.get_user_interaction_bundle(current_user["id"])
    result = await recommender.compute_personalized_recommendations(bundle, limit=limit)
    return result


@router.get("/recommend/mood", response_model=MoodRecommendationsResponse)
async def mood_recommendations(
    mood: str = Query(..., min_length=1),
    language: Optional[str] = Query(None),
    limit: int = Query(24, ge=1, le=50),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
):
    bundle = (
        database.get_user_interaction_bundle(current_user["id"])
        if current_user is not None
        else None
    )
    result = await recommender.recommend_by_mood(
        mood_key=mood,
        user_bundle=bundle,
        language=language,
        limit=limit,
    )
    return result
