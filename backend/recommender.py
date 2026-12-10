"""Modular ML & Recommendation Engine for CineMatch AI.

Combines:
- Existing TF-IDF + Cosine Similarity content-based filtering (df.pkl, tfidf_matrix.pkl, tfidf.pkl)
- Personalized user profile vectorization in TF-IDF space (positive & negative signals)
- Genre affinity & language preference scoring
- Configurable Mood-to-Genre discovery with TMDB integration + local dataset fallback
- Human-readable recommendation explanations
"""

import asyncio
import math
import os
import pickle
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from fastapi import HTTPException
from scipy.sparse import csr_matrix

from backend import config
from backend.tmdb_client import (
    is_tmdb_configured,
    make_backdrop_url,
    make_img_url,
    resolve_genre_names,
    tmdb_discover_movies,
    tmdb_movie_details_raw,
    tmdb_search_first,
)

# =========================
# GLOBAL ARTIFACT STATE
# =========================
df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
tfidf_obj: Any = None

TITLE_TO_IDX: Dict[str, int] = {}
TMDB_ID_TO_IDX: Dict[int, int] = {}

# Precomputed arrays aligned with df rows for fast vectorized scoring
DF_GENRE_SETS: List[frozenset] = []
DF_TMDB_IDS: List[Optional[int]] = []
DF_LANGUAGES: List[str] = []
DF_RELEASE_DATES: List[str] = []
DF_POSTER_PATHS: List[Optional[str]] = []
DF_VOTE_COUNTS: np.ndarray = np.array([])
DF_POPULARITY: np.ndarray = np.array([])
DF_VOTE_AVG: np.ndarray = np.array([])

# In-memory cache of live TMDB metadata keyed by tmdb_id to avoid redundant requests
_LIVE_CARD_CACHE: Dict[int, Dict[str, Any]] = {}


def norm_title(t: str) -> str:
    return str(t).strip().lower()


def _parse_df_genres(raw_genres: Any) -> frozenset:
    """Parse space-separated genre string from df.pkl into normalized genre names."""
    if not raw_genres or pd.isna(raw_genres):
        return frozenset()
    text = str(raw_genres)
    # Handle split multi-word TMDB genres in df.pkl
    text = text.replace("Science Fiction", "Science_Fiction").replace("TV Movie", "TV_Movie")
    tokens = text.split()
    out: Set[str] = set()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "Science" and i + 1 < len(tokens) and tokens[i + 1] == "Fiction":
            out.add("Science Fiction")
            i += 2
            continue
        if tok == "TV" and i + 1 < len(tokens) and tokens[i + 1] == "Movie":
            out.add("TV Movie")
            i += 2
            continue
        if tok == "Science_Fiction":
            out.add("Science Fiction")
        elif tok == "TV_Movie":
            out.add("TV Movie")
        else:
            normalized = config.normalize_genre_name(tok)
            if normalized:
                out.add(normalized)
        i += 1
    return frozenset(out)


def build_title_to_idx_map(indices: Any, frame: Optional[pd.DataFrame] = None) -> Dict[str, int]:
    """Build normalized title -> row index map, preferring higher popularity on duplicate titles."""
    title_to_idx: Dict[str, int] = {}
    pop_col = (
        pd.to_numeric(frame["popularity"], errors="coerce").fillna(0.0).to_numpy()
        if frame is not None and "popularity" in frame.columns
        else None
    )

    def _insert(k: Any, v: Any) -> None:
        key = norm_title(k)
        idx = int(v)
        if key not in title_to_idx:
            title_to_idx[key] = idx
        elif pop_col is not None and idx < len(pop_col) and title_to_idx[key] < len(pop_col):
            if pop_col[idx] > pop_col[title_to_idx[key]]:
                title_to_idx[key] = idx

    if isinstance(indices, dict):
        for k, v in indices.items():
            _insert(k, v)
        return title_to_idx
    try:
        for k, v in indices.items():
            _insert(k, v)
        return title_to_idx
    except Exception as e:
        raise RuntimeError(
            "indices.pkl must be dict or pandas Series-like (with .items())"
        ) from e


def _load_metadata_lookup() -> Dict[str, Dict[str, Any]]:
    """Load lightweight columns from movies_metadata.csv if present."""
    if not os.path.exists(config.METADATA_CSV_PATH):
        return {}
    try:
        cols = ["id", "title", "original_language", "release_date", "poster_path", "vote_count"]
        meta = pd.read_csv(
            config.METADATA_CSV_PATH,
            usecols=lambda c: c in cols,
            low_memory=False,
        )
        lookup: Dict[str, Dict[str, Any]] = {}
        for row in meta.itertuples(index=False):
            title = getattr(row, "title", None)
            if not title or pd.isna(title):
                continue
            raw_id = getattr(row, "id", None)
            try:
                tmdb_id = int(str(raw_id).strip())
            except Exception:
                continue
            key = norm_title(title)
            vc = getattr(row, "vote_count", 0)
            try:
                vote_count = float(vc) if not pd.isna(vc) else 0.0
            except Exception:
                vote_count = 0.0
            if key not in lookup or vote_count > lookup[key]["vote_count"]:
                lang = getattr(row, "original_language", None)
                rel = getattr(row, "release_date", None)
                poster = getattr(row, "poster_path", None)
                lookup[key] = {
                    "tmdb_id": tmdb_id,
                    "language": str(lang).strip() if lang and not pd.isna(lang) else "en",
                    "release_date": str(rel).strip() if rel and not pd.isna(rel) else None,
                    "poster_path": str(poster).strip() if poster and not pd.isna(poster) else None,
                    "vote_count": vote_count,
                }
        return lookup
    except Exception:
        return {}


def load_resources() -> None:
    """Load TF-IDF artifacts and precompute fast lookup tables."""
    global df, indices_obj, tfidf_matrix, tfidf_obj
    global TITLE_TO_IDX, TMDB_ID_TO_IDX
    global DF_GENRE_SETS, DF_TMDB_IDS, DF_LANGUAGES, DF_RELEASE_DATES, DF_POSTER_PATHS
    global DF_VOTE_COUNTS, DF_POPULARITY, DF_VOTE_AVG

    with open(config.DF_PATH, "rb") as f:
        df = pickle.load(f)
    with open(config.INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)
    with open(config.TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)
    with open(config.TFIDF_PATH, "rb") as f:
        tfidf_obj = pickle.load(f)

    if df is None or "title" not in df.columns:
        raise RuntimeError("df.pkl must contain a DataFrame with a 'title' column")

    TITLE_TO_IDX = build_title_to_idx_map(indices_obj, df)
    meta_lookup = _load_metadata_lookup()

    n = len(df)
    DF_GENRE_SETS = [frozenset() for _ in range(n)]
    DF_TMDB_IDS = [None] * n
    DF_LANGUAGES = ["en"] * n
    DF_RELEASE_DATES = [""] * n
    DF_POSTER_PATHS = [None] * n
    DF_VOTE_COUNTS = np.zeros(n, dtype=np.float64)
    TMDB_ID_TO_IDX = {}

    titles = df["title"].astype(str).tolist()
    genres_col = df["genres"].tolist() if "genres" in df.columns else [""] * n

    for idx in range(n):
        DF_GENRE_SETS[idx] = _parse_df_genres(genres_col[idx])
        m = meta_lookup.get(norm_title(titles[idx]))
        if m:
            tid = m["tmdb_id"]
            DF_TMDB_IDS[idx] = tid
            if tid not in TMDB_ID_TO_IDX:
                TMDB_ID_TO_IDX[tid] = idx
            DF_LANGUAGES[idx] = m["language"] or "en"
            DF_RELEASE_DATES[idx] = m["release_date"] or ""
            DF_POSTER_PATHS[idx] = m["poster_path"]
            DF_VOTE_COUNTS[idx] = m["vote_count"]

    pop_series = pd.to_numeric(df.get("popularity", 0.0), errors="coerce").fillna(0.0)
    vote_series = pd.to_numeric(df.get("vote_average", 0.0), errors="coerce").fillna(0.0)
    DF_POPULARITY = pop_series.to_numpy(dtype=np.float64)
    DF_VOTE_AVG = vote_series.to_numpy(dtype=np.float64)


def ensure_loaded() -> None:
    if df is None or tfidf_matrix is None:
        load_resources()


# =========================
# PRESERVED CONTENT-BASED TF-IDF
# =========================
def get_local_idx_by_title(title: str) -> int:
    ensure_loaded()
    key = norm_title(title)
    if key in TITLE_TO_IDX:
        return int(TITLE_TO_IDX[key])
    raise HTTPException(
        status_code=404, detail=f"Title not found in local dataset: '{title}'"
    )


def tfidf_recommend_titles(
    query_title: str, top_n: int = 10, tmdb_id: Optional[int] = None
) -> List[Tuple[str, float]]:
    """
    Returns list of (title, score) from local df using cosine similarity on TF-IDF matrix.
    Preserves original API behavior and resolves duplicate titles accurately.
    """
    ensure_loaded()
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="TF-IDF resources not loaded")

    idx = TMDB_ID_TO_IDX.get(int(tmdb_id)) if tmdb_id is not None else None
    if idx is None:
        idx = get_local_idx_by_title(query_title)
    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().ravel()
    order = np.argsort(-scores)

    out: List[Tuple[str, float]] = []
    seen_titles: Set[str] = {norm_title(df.iloc[int(idx)]["title"])}
    for i in order:
        ii = int(i)
        if ii == int(idx):
            continue
        try:
            title_i = str(df.iloc[ii]["title"])
        except Exception:
            continue
        tkey = norm_title(title_i)
        if tkey in seen_titles:
            continue
        seen_titles.add(tkey)
        out.append((title_i, float(scores[ii])))
        if len(out) >= top_n:
            break
    return out


# =========================
# LOCAL DATASET HELPERS
# =========================
def get_local_movie_details(tmdb_id: int) -> Optional[Dict[str, Any]]:
    """Return movie details from local dataset when TMDB is unavailable."""
    ensure_loaded()
    idx = TMDB_ID_TO_IDX.get(int(tmdb_id))
    if idx is None or df is None:
        return None
    row = df.iloc[idx]
    return {
        "tmdb_id": int(tmdb_id),
        "title": str(row.get("title") or ""),
        "overview": str(row.get("overview") or "") or None,
        "release_date": DF_RELEASE_DATES[idx] or None,
        "poster_url": make_img_url(DF_POSTER_PATHS[idx]),
        "backdrop_url": None,
        "genres": [{"id": config.GENRE_NAME_TO_ID.get(g.lower(), 0), "name": g} for g in sorted(DF_GENRE_SETS[idx])],
        "original_language": DF_LANGUAGES[idx],
        "vote_average": float(DF_VOTE_AVG[idx]) if DF_VOTE_AVG[idx] else None,
    }


def search_local_movies(query: str, limit: int = 24) -> List[Dict[str, Any]]:
    """Local fallback keyword search when TMDB is unavailable."""
    ensure_loaded()
    if df is None:
        return []
    q = norm_title(query)
    if not q:
        return []
    matches: List[Tuple[float, int]] = []
    titles = df["title"].astype(str).tolist()
    for idx, t in enumerate(titles):
        tl = t.lower()
        if q in tl:
            tid = DF_TMDB_IDS[idx]
            if not tid:
                continue
            exact_bonus = 100.0 if tl == q else (40.0 if tl.startswith(q) else 0.0)
            score = exact_bonus + float(DF_POPULARITY[idx]) + float(DF_VOTE_AVG[idx])
            matches.append((score, idx))
    matches.sort(key=lambda x: -x[0])
    out: List[Dict[str, Any]] = []
    for _, idx in matches[:limit]:
        out.append(_local_row_to_card_dict(idx))
    return out


def home_local_movies(category: str = "popular", limit: int = 24) -> List[Dict[str, Any]]:
    """Local fallback home feed when TMDB is unavailable."""
    ensure_loaded()
    if df is None:
        return []
    n = len(df)
    candidates: List[Tuple[float, int]] = []
    for idx in range(n):
        tid = DF_TMDB_IDS[idx]
        if not tid:
            continue
        vc = DF_VOTE_COUNTS[idx]
        if category == "top_rated" and vc < 300:
            continue
        elif vc < 50:
            continue
        if category == "top_rated":
            s = float(DF_VOTE_AVG[idx]) * 10.0 + math.log1p(max(0.0, float(DF_POPULARITY[idx])))
        else:
            s = float(DF_POPULARITY[idx]) + float(DF_VOTE_AVG[idx]) * 1.5
        candidates.append((s, idx))
    candidates.sort(key=lambda x: -x[0])
    return [_local_row_to_card_dict(idx) for _, idx in candidates[:limit]]


def _local_row_to_card_dict(idx: int) -> Dict[str, Any]:
    row = df.iloc[idx]  # type: ignore[union-attr]
    tid = DF_TMDB_IDS[idx] or (10_000_000 + idx)
    # Only use 2017 CSV poster paths in offline fallback mode; live TMDB replaces stale hashes
    local_poster = None if is_tmdb_configured() else make_img_url(DF_POSTER_PATHS[idx])
    return {
        "tmdb_id": int(tid),
        "title": str(row.get("title") or "Untitled"),
        "poster_url": local_poster,
        "release_date": DF_RELEASE_DATES[idx] or None,
        "vote_average": float(DF_VOTE_AVG[idx]) if DF_VOTE_AVG[idx] else None,
        "overview": str(row.get("overview") or "") or None,
        "genres": sorted(DF_GENRE_SETS[idx]),
        "language": DF_LANGUAGES[idx],
        "_needs_live_tmdb": is_tmdb_configured(),
    }


# =========================
# CONCURRENT TMDB CARD ENRICHMENT
# =========================
async def _enrich_card_with_tmdb(card: Dict[str, Any], sem: asyncio.Semaphore) -> Dict[str, Any]:
    """Attach fresh live TMDB poster/backdrop/rating for local dataset cards."""
    if not is_tmdb_configured():
        return card

    needs_live = bool(card.get("_needs_live_tmdb")) or not card.get("poster_url")
    tid = int(card.get("tmdb_id") or 0)
    if not needs_live:
        return card

    if tid in _LIVE_CARD_CACHE:
        cached = _LIVE_CARD_CACHE[tid]
        out = dict(card)
        out.pop("_needs_live_tmdb", None)
        out.update(cached)
        return out

    m: Optional[Dict[str, Any]] = None
    async with sem:
        if 0 < tid < 10_000_000:
            m = await tmdb_movie_details_raw(tid)
        if not m:
            m = await tmdb_search_first(card["title"])

    out = dict(card)
    out.pop("_needs_live_tmdb", None)
    if not m:
        return out

    live_fields: Dict[str, Any] = {
        "tmdb_id": int(m["id"]),
        "poster_url": make_img_url(m.get("poster_path")) or out.get("poster_url"),
        "backdrop_url": make_backdrop_url(m.get("backdrop_path")) or out.get("backdrop_url"),
        "release_date": m.get("release_date") or out.get("release_date"),
        "vote_average": m.get("vote_average") if m.get("vote_average") is not None else out.get("vote_average"),
        "overview": m.get("overview") or out.get("overview"),
        "language": m.get("original_language") or out.get("language"),
    }
    if not out.get("genres"):
        if m.get("genres"):
            live_fields["genres"] = [g["name"] for g in m["genres"] if g.get("name")]
        elif m.get("genre_ids"):
            live_fields["genres"] = resolve_genre_names(m.get("genre_ids"))

    _LIVE_CARD_CACHE[tid] = live_fields
    out.update(live_fields)
    return out


def _annotate_user_state(card: Dict[str, Any], user_bundle: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not user_bundle:
        return card
    tid = int(card["tmdb_id"])
    feedback_map = {int(f["tmdb_id"]): f["feedback"] for f in user_bundle.get("feedback", [])}
    rating_map = {int(r["tmdb_id"]): float(r["rating"]) for r in user_bundle.get("ratings", [])}
    watchlist_ids = {int(w["tmdb_id"]) for w in user_bundle.get("watchlist", [])}

    out = dict(card)
    out["user_feedback"] = feedback_map.get(tid)
    out["user_rating"] = rating_map.get(tid)
    out["in_watchlist"] = tid in watchlist_ids
    return out


# =========================
# PERSONALIZED RECOMMENDATION ENGINE
# =========================
def _movie_vector_from_interaction(item: Dict[str, Any]) -> Optional[csr_matrix]:
    """Map an interacted movie to a normalized sparse TF-IDF vector."""
    if tfidf_matrix is None:
        return None
    tid = item.get("tmdb_id")
    title = str(item.get("title") or "")

    idx = None
    if tid is not None and int(tid) in TMDB_ID_TO_IDX:
        idx = TMDB_ID_TO_IDX[int(tid)]
    elif norm_title(title) in TITLE_TO_IDX:
        idx = TITLE_TO_IDX[norm_title(title)]

    if idx is not None:
        return tfidf_matrix[idx]

    if tfidf_obj is not None:
        genres_text = " ".join(item.get("genres") or [])
        synthetic_doc = f"{title} {genres_text}".strip()
        if synthetic_doc:
            return tfidf_obj.transform([synthetic_doc])
    return None


def _l2_normalize_sparse(vec: csr_matrix) -> Optional[csr_matrix]:
    norm = float(np.sqrt(vec.multiply(vec).sum()))
    if norm <= 1e-12:
        return None
    return vec / norm


def _build_personalized_explanation(
    matched_genres: List[str],
    anchor_title: Optional[str],
    tfidf_sim: float,
    lang_matched: bool,
    language: str,
    is_cold_start: bool,
) -> str:
    if is_cold_start:
        if matched_genres:
            g_str = " and ".join(matched_genres[:2])
            return f"Recommended because you like {g_str} movies."
        if lang_matched:
            lang_name = config.LANGUAGE_OPTIONS.get(language, language.upper())
            return f"Popular top-rated {lang_name} pick to get your profile started."
        return "Popular top-rated movie — select favourite genres or rate films to personalize."

    parts: List[str] = []
    if anchor_title and tfidf_sim >= 0.08:
        parts.append(f"you enjoyed similar movies like {anchor_title}")
    if matched_genres:
        g_str = " and ".join(matched_genres[:2])
        parts.append(f"you like {g_str} movies")
    if lang_matched and language != "en":
        lang_name = config.LANGUAGE_OPTIONS.get(language, language.upper())
        parts.append(f"it matches your {lang_name} language preference")

    if not parts:
        return "Recommended based on your overall viewing taste and high community ratings."
    return "Recommended because " + " and ".join(parts) + "."


async def compute_personalized_recommendations(
    user_bundle: Dict[str, Any],
    limit: int = 24,
) -> Dict[str, Any]:
    """
    Generate personalized movie recommendations combining:
    1. User TF-IDF preference vector + cosine similarity (positive & negative feedback)
    2. Explicit favourite genres + learned genre weights from ratings/likes
    3. Preferred languages
    4. Movie quality & popularity prior
    5. Cold-start handling for new users
    """
    ensure_loaded()
    assert df is not None and tfidf_matrix is not None

    prefs = user_bundle.get("preferences", {})
    fav_genres_raw = prefs.get("favourite_genres") or []
    fav_genres = [config.normalize_genre_name(g) for g in fav_genres_raw if config.normalize_genre_name(g)]
    pref_langs = [str(l).lower() for l in (prefs.get("preferred_languages") or ["en"])]

    ratings = user_bundle.get("ratings") or []
    liked = user_bundle.get("liked") or []
    disliked = user_bundle.get("disliked") or []
    history = user_bundle.get("watch_history") or []

    # Build exclusion sets (avoid already watched or disliked movies)
    excluded_ids: Set[int] = set()
    excluded_titles: Set[str] = set()
    for item in history + disliked + ratings:
        if item.get("tmdb_id"):
            excluded_ids.add(int(item["tmdb_id"]))
        if item.get("title"):
            excluded_titles.add(norm_title(item["title"]))

    # Aggregate interaction weights per movie
    positive_signals: List[Tuple[Dict[str, Any], float]] = []
    negative_signals: List[Tuple[Dict[str, Any], float]] = []

    liked_ids = {int(x["tmdb_id"]) for x in liked}
    disliked_ids = {int(x["tmdb_id"]) for x in disliked}
    rated_ids = {int(x["tmdb_id"]) for x in ratings}

    for item in liked:
        positive_signals.append((item, 1.0))

    for item in ratings:
        r = float(item["rating"])
        tid = int(item["tmdb_id"])
        if r >= 3.5:
            w = (r - 2.5) / 2.5  # 3.5->0.4, 4.0->0.6, 5.0->1.0
            if tid in liked_ids:
                w += 0.35
            positive_signals.append((item, w))
        elif r <= 2.0:
            w = (2.5 - r) / 2.0  # 2.0->0.25, 1.0->0.75
            negative_signals.append((item, w))

    for item in history:
        tid = int(item["tmdb_id"])
        if tid not in liked_ids and tid not in disliked_ids and tid not in rated_ids:
            positive_signals.append((item, 0.35))

    for item in disliked:
        negative_signals.append((item, 0.9))

    has_interactions = len(positive_signals) > 0 or len(negative_signals) > 0
    is_cold_start = len(positive_signals) == 0

    # Build Genre Affinity Dictionary
    genre_weights: Dict[str, float] = {}
    for g in fav_genres:
        genre_weights[g] = genre_weights.get(g, 0.0) + 1.0

    for item, w in positive_signals:
        item_genres = item.get("genres") or []
        if not item_genres and item.get("tmdb_id") and int(item["tmdb_id"]) in TMDB_ID_TO_IDX:
            item_genres = list(DF_GENRE_SETS[TMDB_ID_TO_IDX[int(item["tmdb_id"])]])
        for g in item_genres:
            ng = config.normalize_genre_name(g)
            if ng:
                genre_weights[ng] = genre_weights.get(ng, 0.0) + 0.65 * w

    for item, w in negative_signals:
        item_genres = item.get("genres") or []
        if not item_genres and item.get("tmdb_id") and int(item["tmdb_id"]) in TMDB_ID_TO_IDX:
            item_genres = list(DF_GENRE_SETS[TMDB_ID_TO_IDX[int(item["tmdb_id"])]])
        for g in item_genres:
            ng = config.normalize_genre_name(g)
            if ng:
                genre_weights[ng] = genre_weights.get(ng, 0.0) - 0.5 * w

    # Build TF-IDF Profile Vectors
    n_movies = len(df)
    pos_sim = np.zeros(n_movies, dtype=np.float64)
    neg_sim = np.zeros(n_movies, dtype=np.float64)

    anchor_items: List[Tuple[str, csr_matrix, float]] = []

    if positive_signals:
        pos_vec = csr_matrix((1, tfidf_matrix.shape[1]), dtype=np.float64)
        for item, w in positive_signals:
            mv = _movie_vector_from_interaction(item)
            if mv is not None:
                pos_vec = pos_vec + mv * w
                anchor_items.append((str(item.get("title") or ""), mv, w))
        pos_norm = _l2_normalize_sparse(pos_vec)
        if pos_norm is not None:
            pos_sim = (tfidf_matrix @ pos_norm.T).toarray().ravel()
    elif fav_genres and tfidf_obj is not None:
        # Cold-start TF-IDF projection using user's favourite genres
        genre_query_vec = _l2_normalize_sparse(tfidf_obj.transform([" ".join(fav_genres)]))
        if genre_query_vec is not None:
            pos_sim = (tfidf_matrix @ genre_query_vec.T).toarray().ravel()

    if negative_signals:
        neg_vec = csr_matrix((1, tfidf_matrix.shape[1]), dtype=np.float64)
        for item, w in negative_signals:
            mv = _movie_vector_from_interaction(item)
            if mv is not None:
                neg_vec = neg_vec + mv * w
        neg_norm = _l2_normalize_sparse(neg_vec)
        if neg_norm is not None:
            neg_sim = (tfidf_matrix @ neg_norm.T).toarray().ravel()

    # Score Local Candidates
    max_pos_genre_weight = max([v for v in genre_weights.values() if v > 0], default=1.0)
    quality_prior = 0.6 * np.clip(DF_VOTE_AVG / 10.0, 0.0, 1.0) + 0.4 * np.clip(
        np.log1p(np.maximum(DF_POPULARITY, 0.0)) / 5.0, 0.0, 1.0
    )

    # Pre-filter by minimum vote_count when available to ensure quality recommendations
    min_vc = 30.0
    valid_mask = (DF_VOTE_COUNTS >= min_vc) | (DF_POPULARITY >= 5.0)

    # Compute fast pre-scores so we only inspect top candidates deeply
    base_scores = (0.48 * pos_sim) - (0.25 * neg_sim) + (0.12 * quality_prior)
    if not valid_mask.all():
        base_scores = np.where(valid_mask, base_scores, base_scores - 0.5)

    # Also boost rows matching favourite/preferred genres directly
    genre_scores = np.zeros(n_movies, dtype=np.float64)
    lang_scores = np.zeros(n_movies, dtype=np.float64)
    if genre_weights:
        pos_genre_set = {g for g, w in genre_weights.items() if w > 0}
        for i in range(n_movies):
            gset = DF_GENRE_SETS[i]
            if gset and pos_genre_set:
                matched_sum = sum(genre_weights.get(g, 0.0) for g in gset)
                # Normalize relative to top possible 2-genre match
                denom = max(1.0, max_pos_genre_weight * min(2, len(pos_genre_set)))
                genre_scores[i] = max(-0.5, min(1.0, matched_sum / denom))
            if pref_langs:
                lang_scores[i] = 1.0 if DF_LANGUAGES[i] in pref_langs else 0.1
    else:
        for i in range(n_movies):
            if pref_langs:
                lang_scores[i] = 1.0 if DF_LANGUAGES[i] in pref_langs else 0.1

    if is_cold_start:
        # Cold-start weights emphasize selected favourite genres, language & quality
        total_scores = (
            0.22 * pos_sim
            - 0.25 * neg_sim
            + 0.42 * genre_scores
            + 0.16 * lang_scores
            + 0.20 * quality_prior
        )
    else:
        # Personalized hybrid weights
        total_scores = (
            0.46 * pos_sim
            - 0.25 * neg_sim
            + 0.26 * genre_scores
            + 0.11 * lang_scores
            + 0.17 * quality_prior
        )
    total_scores = np.where(valid_mask, total_scores, total_scores - 0.5)

    # Gather top local candidates
    candidate_pool_size = min(n_movies, max(limit * 4, 80))
    top_indices = np.argpartition(-total_scores, candidate_pool_size)[:candidate_pool_size]
    top_indices = top_indices[np.argsort(-total_scores[top_indices])]

    selected_cards: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set(excluded_ids)
    seen_titles: Set[str] = set(excluded_titles)

    pos_genre_keys = {g for g, w in sorted(genre_weights.items(), key=lambda x: -x[1]) if w > 0}

    for idx_np in top_indices:
        idx = int(idx_np)
        tid = DF_TMDB_IDS[idx]
        title = str(df.iloc[idx]["title"])
        tkey = norm_title(title)
        if tid and tid in seen_ids:
            continue
        if tkey in seen_titles:
            continue

        # Find closest positively interacted movie for explainability
        best_anchor_title: Optional[str] = None
        best_anchor_sim = 0.0
        if anchor_items:
            cand_vec = tfidf_matrix[idx]
            for a_title, a_vec, a_w in anchor_items[:12]:
                sim_val = float((cand_vec @ a_vec.T).toarray().ravel()[0])
                if sim_val * (0.7 + 0.3 * a_w) > best_anchor_sim:
                    best_anchor_sim = sim_val
                    best_anchor_title = a_title

        matched_genres = [g for g in sorted(DF_GENRE_SETS[idx]) if g in pos_genre_keys]
        # Order matched genres by user weight descending
        matched_genres.sort(key=lambda g: -genre_weights.get(g, 0.0))

        lang = DF_LANGUAGES[idx]
        explanation = _build_personalized_explanation(
            matched_genres=matched_genres,
            anchor_title=best_anchor_title,
            tfidf_sim=float(pos_sim[idx]),
            lang_matched=(lang in pref_langs),
            language=lang,
            is_cold_start=is_cold_start,
        )

        card = _local_row_to_card_dict(idx)
        card["score"] = round(float(max(0.0, total_scores[idx])), 4)
        card["explanation"] = explanation
        selected_cards.append(card)
        if tid:
            seen_ids.add(int(tid))
        seen_titles.add(tkey)

        if len(selected_cards) >= limit:
            break

    # For cold-start or when TMDB is configured, also blend fresh TMDB discover results
    # matching user's favourite genres & language (especially helpful for recent movies!)
    if is_tmdb_configured() and (fav_genres or is_cold_start):
        genre_ids = [
            config.GENRE_NAME_TO_ID[g.lower()]
            for g in fav_genres
            if g.lower() in config.GENRE_NAME_TO_ID
        ]
        lang_filter = pref_langs[0] if len(pref_langs) == 1 else None
        tmdb_discover = await tmdb_discover_movies(
            genre_ids=genre_ids[:3] if genre_ids else None,
            genre_mode="or",
            language=lang_filter,
            sort_by="popularity.desc",
            min_vote_count=120,
            page=1,
        )
        tmdb_cards: List[Dict[str, Any]] = []
        for m in tmdb_discover:
            tid = int(m["id"])
            tkey = norm_title(m.get("title") or "")
            if tid in seen_ids or tkey in seen_titles:
                continue
            m_genres = resolve_genre_names(m.get("genre_ids"))
            matched_g = [g for g in m_genres if g in pos_genre_keys]
            if not matched_g and fav_genres:
                matched_g = [g for g in m_genres if g in fav_genres]
            lang = m.get("original_language") or "en"
            # Compute hybrid score combining TF-IDF projection (if available), genre match & quality
            g_match_ratio = len(matched_g) / max(1, min(3, len(pos_genre_keys) or 1))
            qual = 0.6 * (float(m.get("vote_average") or 0.0) / 10.0) + 0.4 * min(
                1.0, math.log1p(float(m.get("popularity") or 0.0)) / 6.0
            )
            t_score = 0.55 * g_match_ratio + 0.30 * qual + (0.15 if lang in pref_langs else 0.0)
            tmdb_cards.append(
                {
                    "tmdb_id": tid,
                    "title": m.get("title") or "Untitled",
                    "poster_url": make_img_url(m.get("poster_path")),
                    "backdrop_url": make_backdrop_url(m.get("backdrop_path")),
                    "release_date": m.get("release_date"),
                    "vote_average": m.get("vote_average"),
                    "overview": m.get("overview"),
                    "genres": m_genres,
                    "language": lang,
                    "score": round(float(t_score), 4),
                    "explanation": _build_personalized_explanation(
                        matched_genres=matched_g,
                        anchor_title=anchor_items[0][0] if anchor_items else None,
                        tfidf_sim=0.0,
                        lang_matched=(lang in pref_langs),
                        language=lang,
                        is_cold_start=is_cold_start,
                    ),
                }
            )
            seen_ids.add(tid)
            seen_titles.add(tkey)

        if is_cold_start and tmdb_cards:
            # Blend TMDB fresh discover picks first, followed by local top picks
            combined = tmdb_cards[: limit // 2 + 4] + selected_cards
            selected_cards = combined[:limit]
        elif tmdb_cards:
            # Mix a few high-scoring fresh TMDB picks into personalized results
            combined = selected_cards[: max(1, limit - 6)] + tmdb_cards[:6]
            selected_cards = combined[:limit]

    # Concurrently enrich posters from TMDB for local picks if TMDB is available
    if is_tmdb_configured() and selected_cards:
        sem = asyncio.Semaphore(10)
        selected_cards = list(
            await asyncio.gather(*[_enrich_card_with_tmdb(c, sem) for c in selected_cards])
        )

    annotated = [_annotate_user_state(c, user_bundle) for c in selected_cards]

    strategy = (
        "cold_start_genre_language"
        if is_cold_start and fav_genres
        else ("cold_start_popular" if is_cold_start else "hybrid_tfidf_preference")
    )
    return {
        "strategy": strategy,
        "is_cold_start": is_cold_start,
        "signal_summary": {
            "favourite_genres": fav_genres,
            "preferred_languages": pref_langs,
            "ratings_count": len(ratings),
            "liked_count": len(liked),
            "disliked_count": len(disliked),
            "watch_history_count": len(history),
            "has_interactions": has_interactions,
        },
        "recommendations": annotated,
    }


# =========================
# MOOD-BASED DISCOVERY ENGINE
# =========================
async def recommend_by_mood(
    mood_key: str,
    user_bundle: Optional[Dict[str, Any]] = None,
    language: Optional[str] = None,
    limit: int = 24,
) -> Dict[str, Any]:
    """
    Discover movies matching a selected mood using configurable mood-to-genre mapping,
    TMDB Discover API (with local dataset fallback), and relevance/rating/popularity ranking.
    """
    key = mood_key.strip().lower()
    if key not in config.MOOD_CONFIG:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported mood '{mood_key}'. Valid moods: {list(config.MOOD_CONFIG.keys())}",
        )

    mood = config.MOOD_CONFIG[key]
    target_genre_ids: List[int] = mood["genre_ids"]
    target_genres: Set[str] = {config.normalize_genre_name(g) for g in mood["genres"]}
    keywords: List[str] = mood.get("keywords", [])

    disliked_ids: Set[int] = set()
    if user_bundle:
        disliked_ids = {int(d["tmdb_id"]) for d in user_bundle.get("disliked", [])}

    candidates: List[Dict[str, Any]] = []

    if is_tmdb_configured():
        # Fetch both OR-matched (broader pool) and primary sort pages
        raw_page1 = await tmdb_discover_movies(
            genre_ids=target_genre_ids,
            genre_mode="or",
            language=language,
            sort_by=mood.get("sort_by", "popularity.desc"),
            min_vote_count=mood.get("min_vote_count", 100),
            max_release_date=mood.get("max_release_date"),
            page=1,
        )
        raw_page2 = await tmdb_discover_movies(
            genre_ids=target_genre_ids[:2],
            genre_mode="and",
            language=language,
            sort_by="popularity.desc",
            min_vote_count=max(50, int(mood.get("min_vote_count", 100) * 0.6)),
            max_release_date=mood.get("max_release_date"),
            page=1,
        )

        seen_raw: Set[int] = set()
        for m in raw_page2 + raw_page1:
            tid = int(m["id"])
            if tid in seen_raw or tid in disliked_ids:
                continue
            seen_raw.add(tid)
            m_gids = set(m.get("genre_ids") or [])
            m_genres = resolve_genre_names(list(m_gids))

            # Genre relevance: overlap with target mood genres
            overlap = len(m_gids.intersection(target_genre_ids))
            genre_rel = overlap / max(1, len(target_genre_ids))

            # Keyword relevance in overview/title (especially helpful for Motivated / Nostalgic)
            text_blob = f"{m.get('title', '')} {m.get('overview', '')}".lower()
            kw_hits = sum(1 for kw in keywords if kw in text_blob)
            kw_bonus = min(0.25, kw_hits * 0.08)

            vote_avg = float(m.get("vote_average") or 0.0)
            pop = float(m.get("popularity") or 0.0)
            rating_norm = vote_avg / 10.0
            pop_norm = min(1.0, math.log1p(max(0.0, pop)) / 6.0)

            mood_score = 0.42 * genre_rel + 0.30 * rating_norm + 0.20 * pop_norm + kw_bonus

            matched_names = [g for g in m_genres if g in target_genres] or m_genres[:2]
            genres_str = ", ".join(matched_names[:2]) if matched_names else ", ".join(mood["genres"][:2])
            explanation = (
                f"Matches your {mood['label']} {mood['emoji']} mood "
                f"({genres_str} • {vote_avg:.1f}★)"
            )

            candidates.append(
                {
                    "tmdb_id": tid,
                    "title": m.get("title") or "Untitled",
                    "poster_url": make_img_url(m.get("poster_path")),
                    "backdrop_url": make_backdrop_url(m.get("backdrop_path")),
                    "release_date": m.get("release_date"),
                    "vote_average": round(vote_avg, 1) if vote_avg else None,
                    "overview": m.get("overview"),
                    "genres": m_genres,
                    "language": m.get("original_language"),
                    "score": round(float(mood_score), 4),
                    "explanation": explanation,
                }
            )

    # Local fallback if TMDB returned nothing or is unconfigured
    if not candidates:
        ensure_loaded()
        assert df is not None
        max_date = mood.get("max_release_date")
        scored_local: List[Tuple[float, int, str]] = []
        for idx in range(len(df)):
            tid = DF_TMDB_IDS[idx]
            if not tid or tid in disliked_ids:
                continue
            if DF_VOTE_COUNTS[idx] < 40:
                continue
            if language and language != "all" and DF_LANGUAGES[idx] != language:
                continue
            if max_date and DF_RELEASE_DATES[idx] and DF_RELEASE_DATES[idx] > max_date:
                continue
            if max_date and not DF_RELEASE_DATES[idx]:
                continue

            gset = DF_GENRE_SETS[idx]
            overlap = len(gset.intersection(target_genres))
            if overlap == 0:
                continue

            genre_rel = overlap / max(1, len(target_genres))
            row = df.iloc[idx]
            text_blob = f"{row.get('title', '')} {row.get('overview', '')}".lower()
            kw_hits = sum(1 for kw in keywords if kw in text_blob)
            kw_bonus = min(0.25, kw_hits * 0.08)

            vote_avg = float(DF_VOTE_AVG[idx])
            pop = float(DF_POPULARITY[idx])
            rating_norm = vote_avg / 10.0
            pop_norm = min(1.0, math.log1p(max(0.0, pop)) / 5.0)
            mood_score = 0.42 * genre_rel + 0.30 * rating_norm + 0.20 * pop_norm + kw_bonus

            matched = sorted(gset.intersection(target_genres))
            explanation = (
                f"Matches your {mood['label']} {mood['emoji']} mood "
                f"({', '.join(matched[:2])} • {vote_avg:.1f}★)"
            )
            scored_local.append((mood_score, idx, explanation))

        scored_local.sort(key=lambda x: -x[0])
        for s, idx, expl in scored_local[:limit]:
            c = _local_row_to_card_dict(idx)
            c["score"] = round(float(s), 4)
            c["explanation"] = expl
            candidates.append(c)

    candidates.sort(key=lambda x: -x["score"])
    final_list = [_annotate_user_state(c, user_bundle) for c in candidates[:limit]]

    return {
        "mood": {
            "key": mood["key"],
            "label": mood["label"],
            "emoji": mood["emoji"],
            "tagline": mood["tagline"],
            "genres": mood.get("display_genres", mood["genres"]),
        },
        "total_results": len(final_list),
        "recommendations": final_list,
    }
