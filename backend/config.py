"""Configuration, TMDB genre/language metadata, and mood-to-genre mappings."""

import os
from typing import Dict, List, Any
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TMDB_API_KEY: str = os.getenv("TMDB_API_KEY", "").strip()
if TMDB_API_KEY in {"", "your_tmdb_api_key_here"}:
    TMDB_API_KEY = ""

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"
TMDB_IMG_ORIG = "https://image.tmdb.org/t/p/original"

DB_PATH = os.getenv("CINEMATCH_DB_PATH") or os.path.join(BASE_DIR, "cinematch.db")
SECRET_KEY = os.getenv("CINEMATCH_SECRET_KEY") or "cinematch-ai-dev-secret-key-change-me"
TOKEN_EXPIRY_SECONDS = int(os.getenv("CINEMATCH_TOKEN_TTL", str(60 * 60 * 24 * 7)))  # 7 days

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")
METADATA_CSV_PATH = os.path.join(BASE_DIR, "movies_metadata.csv")

# Standard TMDB Genre IDs <-> Names
GENRE_ID_TO_NAME: Dict[int, str] = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Science Fiction",
    10770: "TV Movie",
    53: "Thriller",
    10752: "War",
    37: "Western",
}

GENRE_NAME_TO_ID: Dict[str, int] = {v.lower(): k for k, v in GENRE_ID_TO_NAME.items()}
# Friendly aliases
GENRE_ALIASES: Dict[str, str] = {
    "sci-fi": "Science Fiction",
    "scifi": "Science Fiction",
    "science": "Science Fiction",
    "fiction": "Science Fiction",
    "biography": "History",
    "sport": "Drama",
    "sports": "Drama",
    "classic": "Family",
    "classic movies": "Family",
    "musical": "Music",
}

ALL_GENRES: List[str] = sorted(GENRE_ID_TO_NAME.values())

LANGUAGE_OPTIONS: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "it": "Italian",
    "pt": "Portuguese",
}

# Configurable Mood-to-Genre mapping system
MOOD_CONFIG: Dict[str, Dict[str, Any]] = {
    "happy": {
        "key": "happy",
        "label": "Happy",
        "emoji": "😊",
        "tagline": "Uplifting stories, laughs, and feel-good energy",
        "genres": ["Comedy", "Family", "Animation"],
        "genre_ids": [35, 10751, 16],
        "keywords": ["feel-good", "joy", "friendship", "fun", "wedding", "musical", "holiday"],
        "sort_by": "popularity.desc",
        "min_vote_count": 100,
    },
    "sad": {
        "key": "sad",
        "label": "Sad",
        "emoji": "😔",
        "tagline": "Deeply moving dramas and emotional resonance",
        "genres": ["Drama", "Romance"],
        "genre_ids": [18, 10749],
        "keywords": ["loss", "grief", "heartbreak", "emotional", "memory", "sacrifice"],
        "sort_by": "vote_average.desc",
        "min_vote_count": 200,
    },
    "excited": {
        "key": "excited",
        "label": "Excited",
        "emoji": "⚡",
        "tagline": "High-octane action, stunts, and adrenaline rushes",
        "genres": ["Action", "Adventure", "Thriller"],
        "genre_ids": [28, 12, 53],
        "keywords": ["mission", "chase", "battle", "explosion", "hero", "rescue", "heist"],
        "sort_by": "popularity.desc",
        "min_vote_count": 150,
    },
    "romantic": {
        "key": "romantic",
        "label": "Romantic",
        "emoji": "❤️",
        "tagline": "Love stories, chemistry, and unforgettable connections",
        "genres": ["Romance", "Drama"],
        "genre_ids": [10749, 18],
        "keywords": ["love", "romance", "couple", "relationship", "destiny", "passion"],
        "sort_by": "popularity.desc",
        "min_vote_count": 100,
    },
    "relaxed": {
        "key": "relaxed",
        "label": "Relaxed",
        "emoji": "😌",
        "tagline": "Easygoing comedies, cozy vibes, and gentle escapes",
        "genres": ["Comedy", "Family", "Music"],
        "genre_ids": [35, 10751, 10402],
        "keywords": ["vacation", "summer", "music", "neighborhood", "charming", "warm"],
        "sort_by": "vote_average.desc",
        "min_vote_count": 80,
    },
    "suspenseful": {
        "key": "suspenseful",
        "label": "Suspenseful",
        "emoji": "😱",
        "tagline": "Edge-of-your-seat twists, mysteries, and chills",
        "genres": ["Thriller", "Mystery", "Horror"],
        "genre_ids": [53, 9648, 27],
        "keywords": ["detective", "twist", "secret", "murder", "investigation", "disappearance"],
        "sort_by": "popularity.desc",
        "min_vote_count": 120,
    },
    "motivated": {
        "key": "motivated",
        "label": "Motivated",
        "emoji": "🔥",
        "tagline": "Inspiring true stories, triumph, grit, and ambition",
        "genres": ["Drama", "History", "Documentary"],
        "display_genres": ["Biography", "Drama", "Sport"],
        "genre_ids": [18, 36, 99],
        "keywords": ["sport", "champion", "coach", "biography", "true story", "dream", "courage", "boxing", "genius"],
        "sort_by": "vote_average.desc",
        "min_vote_count": 150,
    },
    "nostalgic": {
        "key": "nostalgic",
        "label": "Nostalgic",
        "emoji": "🥹",
        "tagline": "Timeless classics, childhood wonders, and retro adventures",
        "genres": ["Family", "Adventure", "Fantasy"],
        "display_genres": ["Classic Movies", "Family", "Adventure"],
        "genre_ids": [10751, 12, 14],
        "keywords": ["childhood", "classic", "magic", "journey", "memory", "school", "retro"],
        "max_release_date": "2005-12-31",
        "sort_by": "vote_average.desc",
        "min_vote_count": 200,
    },
}


def normalize_genre_name(name: str) -> str:
    cleaned = str(name).strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in GENRE_ALIASES:
        return GENRE_ALIASES[lowered]
    if lowered in GENRE_NAME_TO_ID:
        return GENRE_ID_TO_NAME[GENRE_NAME_TO_ID[lowered]]
    return cleaned.title()
