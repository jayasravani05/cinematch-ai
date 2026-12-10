"""Pydantic schemas for CineMatch AI API validation."""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field, field_validator


# =========================
# AUTH & PROFILE
# =========================
class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)
    display_name: Optional[str] = Field(None, max_length=64)
    favourite_genres: List[str] = Field(default_factory=list)
    preferred_languages: List[str] = Field(default_factory=lambda: ["en"])

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("Please enter a valid email address.")
        return v.strip().lower()


class UserLoginRequest(BaseModel):
    identifier: str = Field(..., min_length=1, description="Username or email")
    password: str = Field(..., min_length=1)


class UserPublic(BaseModel):
    id: int
    username: str
    email: str
    display_name: str
    created_at: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserPublic


class PreferencesUpdateRequest(BaseModel):
    favourite_genres: Optional[List[str]] = None
    preferred_languages: Optional[List[str]] = None
    display_name: Optional[str] = Field(None, max_length=64)


class PreferencesResponse(BaseModel):
    user_id: int
    favourite_genres: List[str]
    preferred_languages: List[str]
    updated_at: str


# =========================
# MOVIE METADATA & CARDS
# =========================
class MoviePayloadBase(BaseModel):
    tmdb_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1, max_length=300)
    poster_url: Optional[str] = None
    genres: List[str] = Field(default_factory=list)
    language: Optional[str] = None


class RatingRequest(MoviePayloadBase):
    rating: float = Field(..., ge=0.5, le=5.0)


class FeedbackRequest(MoviePayloadBase):
    feedback: Literal["like", "dislike"]


class WatchHistoryRequest(MoviePayloadBase):
    pass


class WatchlistAddRequest(MoviePayloadBase):
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


class WatchlistStatusRequest(BaseModel):
    watched: bool = True


# =========================
# RECOMMENDATIONS
# =========================
class RecommendedMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None
    overview: Optional[str] = None
    genres: List[str] = Field(default_factory=list)
    language: Optional[str] = None
    score: float = 0.0
    explanation: str = ""
    user_feedback: Optional[Literal["like", "dislike"]] = None
    user_rating: Optional[float] = None
    in_watchlist: bool = False


class PersonalizedRecommendationsResponse(BaseModel):
    strategy: str
    is_cold_start: bool
    signal_summary: dict
    recommendations: List[RecommendedMovieCard]


class MoodInfo(BaseModel):
    key: str
    label: str
    emoji: str
    tagline: str
    genres: List[str]


class MoodRecommendationsResponse(BaseModel):
    mood: MoodInfo
    total_results: int
    recommendations: List[RecommendedMovieCard]
