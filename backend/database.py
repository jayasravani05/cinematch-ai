"""SQLite database initialization and CRUD helpers for CineMatch AI."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Generator, List, Optional

from backend import config


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(val: Any) -> str:
    return json.dumps(val if val is not None else [])


def _json_loads(val: Optional[str]) -> List[str]:
    if not val:
        return []
    try:
        parsed = json.loads(val)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Generator[sqlite3.Connection, None, None]:
    path = db_path or config.DB_PATH
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                display_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id INTEGER PRIMARY KEY,
                favourite_genres TEXT NOT NULL DEFAULT '[]',
                preferred_languages TEXT NOT NULL DEFAULT '["en"]',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS movie_ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                tmdb_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                poster_url TEXT,
                genres TEXT NOT NULL DEFAULT '[]',
                language TEXT,
                rating REAL NOT NULL CHECK(rating >= 0.5 AND rating <= 5.0),
                rated_at TEXT NOT NULL,
                UNIQUE(user_id, tmdb_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS movie_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                tmdb_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                poster_url TEXT,
                genres TEXT NOT NULL DEFAULT '[]',
                language TEXT,
                feedback TEXT NOT NULL CHECK(feedback IN ('like', 'dislike')),
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, tmdb_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS watch_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                tmdb_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                poster_url TEXT,
                genres TEXT NOT NULL DEFAULT '[]',
                language TEXT,
                watched_at TEXT NOT NULL,
                UNIQUE(user_id, tmdb_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                tmdb_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                poster_url TEXT,
                release_date TEXT,
                vote_average REAL,
                genres TEXT NOT NULL DEFAULT '[]',
                language TEXT,
                status TEXT NOT NULL DEFAULT 'planned' CHECK(status IN ('planned', 'watched')),
                added_at TEXT NOT NULL,
                watched_at TEXT,
                UNIQUE(user_id, tmdb_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_ratings_user ON movie_ratings(user_id);
            CREATE INDEX IF NOT EXISTS idx_feedback_user ON movie_feedback(user_id);
            CREATE INDEX IF NOT EXISTS idx_history_user ON watch_history(user_id);
            CREATE INDEX IF NOT EXISTS idx_watchlist_user ON watchlist(user_id);
            """
        )


def _row_to_user(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return {
        "id": int(row["id"]),
        "username": row["username"],
        "email": row["email"],
        "password_hash": row["password_hash"],
        "display_name": row["display_name"],
        "created_at": row["created_at"],
    }


def create_user(
    username: str,
    email: str,
    password_hash: str,
    display_name: Optional[str] = None,
    favourite_genres: Optional[List[str]] = None,
    preferred_languages: Optional[List[str]] = None,
) -> Dict[str, Any]:
    now = _utc_now()
    clean_display = (display_name or username).strip()
    genres = favourite_genres or []
    languages = preferred_languages or ["en"]

    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO users (username, email, password_hash, display_name, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (username.strip(), email.strip().lower(), password_hash, clean_display, now),
        )
        user_id = int(cur.lastrowid)
        conn.execute(
            """
            INSERT INTO user_preferences (user_id, favourite_genres, preferred_languages, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, _json_dumps(genres), _json_dumps(languages), now),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(row)  # type: ignore[return-value]


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(row)


def get_user_by_identifier(identifier: str) -> Optional[Dict[str, Any]]:
    ident = identifier.strip()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (ident, ident.lower()),
        ).fetchone()
    return _row_to_user(row)


def get_preferences(user_id: int) -> Dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM user_preferences WHERE user_id = ?", (user_id,)
        ).fetchone()
    if row is None:
        return {
            "user_id": user_id,
            "favourite_genres": [],
            "preferred_languages": ["en"],
            "updated_at": _utc_now(),
        }
    return {
        "user_id": int(row["user_id"]),
        "favourite_genres": _json_loads(row["favourite_genres"]),
        "preferred_languages": _json_loads(row["preferred_languages"]),
        "updated_at": row["updated_at"],
    }


def update_preferences(
    user_id: int,
    favourite_genres: Optional[List[str]] = None,
    preferred_languages: Optional[List[str]] = None,
    display_name: Optional[str] = None,
) -> Dict[str, Any]:
    now = _utc_now()
    current = get_preferences(user_id)
    new_genres = favourite_genres if favourite_genres is not None else current["favourite_genres"]
    new_langs = (
        preferred_languages if preferred_languages is not None else current["preferred_languages"]
    )
    if not new_langs:
        new_langs = ["en"]

    with get_connection() as conn:
        if display_name is not None and display_name.strip():
            conn.execute(
                "UPDATE users SET display_name = ? WHERE id = ?",
                (display_name.strip(), user_id),
            )
        conn.execute(
            """
            INSERT INTO user_preferences (user_id, favourite_genres, preferred_languages, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                favourite_genres = excluded.favourite_genres,
                preferred_languages = excluded.preferred_languages,
                updated_at = excluded.updated_at
            """,
            (user_id, _json_dumps(new_genres), _json_dumps(new_langs), now),
        )
    return get_preferences(user_id)


def upsert_rating(
    user_id: int,
    tmdb_id: int,
    title: str,
    rating: float,
    poster_url: Optional[str] = None,
    genres: Optional[List[str]] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    now = _utc_now()
    genres_json = _json_dumps(genres or [])
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO movie_ratings (user_id, tmdb_id, title, poster_url, genres, language, rating, rated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, tmdb_id) DO UPDATE SET
                title = excluded.title,
                poster_url = COALESCE(excluded.poster_url, movie_ratings.poster_url),
                genres = CASE WHEN excluded.genres != '[]' THEN excluded.genres ELSE movie_ratings.genres END,
                language = COALESCE(excluded.language, movie_ratings.language),
                rating = excluded.rating,
                rated_at = excluded.rated_at
            """,
            (user_id, tmdb_id, title, poster_url, genres_json, language, float(rating), now),
        )
        # Rating a movie implies the user watched it
        conn.execute(
            """
            INSERT INTO watch_history (user_id, tmdb_id, title, poster_url, genres, language, watched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, tmdb_id) DO UPDATE SET
                title = excluded.title,
                poster_url = COALESCE(excluded.poster_url, watch_history.poster_url),
                genres = CASE WHEN excluded.genres != '[]' THEN excluded.genres ELSE watch_history.genres END,
                language = COALESCE(excluded.language, watch_history.language),
                watched_at = excluded.watched_at
            """,
            (user_id, tmdb_id, title, poster_url, genres_json, language, now),
        )
        # If in watchlist, mark as watched
        conn.execute(
            """
            UPDATE watchlist
            SET status = 'watched', watched_at = COALESCE(watched_at, ?)
            WHERE user_id = ? AND tmdb_id = ?
            """,
            (now, user_id, tmdb_id),
        )
        row = conn.execute(
            "SELECT * FROM movie_ratings WHERE user_id = ? AND tmdb_id = ?",
            (user_id, tmdb_id),
        ).fetchone()
    return {
        "tmdb_id": int(row["tmdb_id"]),
        "title": row["title"],
        "poster_url": row["poster_url"],
        "genres": _json_loads(row["genres"]),
        "language": row["language"],
        "rating": float(row["rating"]),
        "rated_at": row["rated_at"],
    }


def list_ratings(user_id: int) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM movie_ratings WHERE user_id = ? ORDER BY rated_at DESC",
            (user_id,),
        ).fetchall()
    return [
        {
            "tmdb_id": int(r["tmdb_id"]),
            "title": r["title"],
            "poster_url": r["poster_url"],
            "genres": _json_loads(r["genres"]),
            "language": r["language"],
            "rating": float(r["rating"]),
            "rated_at": r["rated_at"],
        }
        for r in rows
    ]


def upsert_feedback(
    user_id: int,
    tmdb_id: int,
    title: str,
    feedback: str,
    poster_url: Optional[str] = None,
    genres: Optional[List[str]] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    now = _utc_now()
    genres_json = _json_dumps(genres or [])
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO movie_feedback (user_id, tmdb_id, title, poster_url, genres, language, feedback, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, tmdb_id) DO UPDATE SET
                title = excluded.title,
                poster_url = COALESCE(excluded.poster_url, movie_feedback.poster_url),
                genres = CASE WHEN excluded.genres != '[]' THEN excluded.genres ELSE movie_feedback.genres END,
                language = COALESCE(excluded.language, movie_feedback.language),
                feedback = excluded.feedback,
                updated_at = excluded.updated_at
            """,
            (user_id, tmdb_id, title, poster_url, genres_json, language, feedback, now),
        )
        row = conn.execute(
            "SELECT * FROM movie_feedback WHERE user_id = ? AND tmdb_id = ?",
            (user_id, tmdb_id),
        ).fetchone()
    return {
        "tmdb_id": int(row["tmdb_id"]),
        "title": row["title"],
        "poster_url": row["poster_url"],
        "genres": _json_loads(row["genres"]),
        "language": row["language"],
        "feedback": row["feedback"],
        "updated_at": row["updated_at"],
    }


def delete_feedback(user_id: int, tmdb_id: int) -> bool:
    with get_connection() as conn:
        cur = conn.execute(
            "DELETE FROM movie_feedback WHERE user_id = ? AND tmdb_id = ?",
            (user_id, tmdb_id),
        )
        return cur.rowcount > 0


def list_feedback(user_id: int) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM movie_feedback WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    return [
        {
            "tmdb_id": int(r["tmdb_id"]),
            "title": r["title"],
            "poster_url": r["poster_url"],
            "genres": _json_loads(r["genres"]),
            "language": r["language"],
            "feedback": r["feedback"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def record_watch_history(
    user_id: int,
    tmdb_id: int,
    title: str,
    poster_url: Optional[str] = None,
    genres: Optional[List[str]] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    now = _utc_now()
    genres_json = _json_dumps(genres or [])
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO watch_history (user_id, tmdb_id, title, poster_url, genres, language, watched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, tmdb_id) DO UPDATE SET
                title = excluded.title,
                poster_url = COALESCE(excluded.poster_url, watch_history.poster_url),
                genres = CASE WHEN excluded.genres != '[]' THEN excluded.genres ELSE watch_history.genres END,
                language = COALESCE(excluded.language, watch_history.language),
                watched_at = excluded.watched_at
            """,
            (user_id, tmdb_id, title, poster_url, genres_json, language, now),
        )
        conn.execute(
            """
            UPDATE watchlist
            SET status = 'watched', watched_at = COALESCE(watched_at, ?)
            WHERE user_id = ? AND tmdb_id = ?
            """,
            (now, user_id, tmdb_id),
        )
        row = conn.execute(
            "SELECT * FROM watch_history WHERE user_id = ? AND tmdb_id = ?",
            (user_id, tmdb_id),
        ).fetchone()
    return {
        "tmdb_id": int(row["tmdb_id"]),
        "title": row["title"],
        "poster_url": row["poster_url"],
        "genres": _json_loads(row["genres"]),
        "language": row["language"],
        "watched_at": row["watched_at"],
    }


def list_watch_history(user_id: int) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM watch_history WHERE user_id = ? ORDER BY watched_at DESC",
            (user_id,),
        ).fetchall()
    return [
        {
            "tmdb_id": int(r["tmdb_id"]),
            "title": r["title"],
            "poster_url": r["poster_url"],
            "genres": _json_loads(r["genres"]),
            "language": r["language"],
            "watched_at": r["watched_at"],
        }
        for r in rows
    ]


def add_to_watchlist(
    user_id: int,
    tmdb_id: int,
    title: str,
    poster_url: Optional[str] = None,
    release_date: Optional[str] = None,
    vote_average: Optional[float] = None,
    genres: Optional[List[str]] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    now = _utc_now()
    genres_json = _json_dumps(genres or [])
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO watchlist (
                user_id, tmdb_id, title, poster_url, release_date, vote_average,
                genres, language, status, added_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'planned', ?)
            ON CONFLICT(user_id, tmdb_id) DO UPDATE SET
                title = excluded.title,
                poster_url = COALESCE(excluded.poster_url, watchlist.poster_url),
                release_date = COALESCE(excluded.release_date, watchlist.release_date),
                vote_average = COALESCE(excluded.vote_average, watchlist.vote_average),
                genres = CASE WHEN excluded.genres != '[]' THEN excluded.genres ELSE watchlist.genres END,
                language = COALESCE(excluded.language, watchlist.language)
            """,
            (
                user_id,
                tmdb_id,
                title,
                poster_url,
                release_date,
                vote_average,
                genres_json,
                language,
                now,
            ),
        )
        row = conn.execute(
            "SELECT * FROM watchlist WHERE user_id = ? AND tmdb_id = ?",
            (user_id, tmdb_id),
        ).fetchone()
    return _row_to_watchlist(row)


def _row_to_watchlist(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "tmdb_id": int(row["tmdb_id"]),
        "title": row["title"],
        "poster_url": row["poster_url"],
        "release_date": row["release_date"],
        "vote_average": float(row["vote_average"]) if row["vote_average"] is not None else None,
        "genres": _json_loads(row["genres"]),
        "language": row["language"],
        "status": row["status"],
        "added_at": row["added_at"],
        "watched_at": row["watched_at"],
    }


def list_watchlist(user_id: int, status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        if status_filter in {"planned", "watched"}:
            rows = conn.execute(
                """
                SELECT w.*, r.rating AS user_rating
                FROM watchlist w
                LEFT JOIN movie_ratings r ON w.user_id = r.user_id AND w.tmdb_id = r.tmdb_id
                WHERE w.user_id = ? AND w.status = ?
                ORDER BY w.added_at DESC
                """,
                (user_id, status_filter),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT w.*, r.rating AS user_rating
                FROM watchlist w
                LEFT JOIN movie_ratings r ON w.user_id = r.user_id AND w.tmdb_id = r.tmdb_id
                WHERE w.user_id = ?
                ORDER BY w.added_at DESC
                """,
                (user_id,),
            ).fetchall()
    out = []
    for r in rows:
        item = _row_to_watchlist(r)
        item["user_rating"] = float(r["user_rating"]) if r["user_rating"] is not None else None
        out.append(item)
    return out


def mark_watchlist_watched(user_id: int, tmdb_id: int, watched: bool = True) -> Optional[Dict[str, Any]]:
    now = _utc_now()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM watchlist WHERE user_id = ? AND tmdb_id = ?",
            (user_id, tmdb_id),
        ).fetchone()
        if row is None:
            return None

        new_status = "watched" if watched else "planned"
        watched_at = now if watched else None
        conn.execute(
            "UPDATE watchlist SET status = ?, watched_at = ? WHERE user_id = ? AND tmdb_id = ?",
            (new_status, watched_at, user_id, tmdb_id),
        )
        if watched:
            conn.execute(
                """
                INSERT INTO watch_history (user_id, tmdb_id, title, poster_url, genres, language, watched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, tmdb_id) DO UPDATE SET watched_at = excluded.watched_at
                """,
                (
                    user_id,
                    tmdb_id,
                    row["title"],
                    row["poster_url"],
                    row["genres"],
                    row["language"],
                    now,
                ),
            )
        updated = conn.execute(
            "SELECT * FROM watchlist WHERE user_id = ? AND tmdb_id = ?",
            (user_id, tmdb_id),
        ).fetchone()
    return _row_to_watchlist(updated)


def remove_from_watchlist(user_id: int, tmdb_id: int) -> bool:
    with get_connection() as conn:
        cur = conn.execute(
            "DELETE FROM watchlist WHERE user_id = ? AND tmdb_id = ?",
            (user_id, tmdb_id),
        )
        return cur.rowcount > 0


def get_user_interaction_bundle(user_id: int) -> Dict[str, Any]:
    prefs = get_preferences(user_id)
    ratings = list_ratings(user_id)
    feedback = list_feedback(user_id)
    history = list_watch_history(user_id)
    watchlist = list_watchlist(user_id)

    liked = [f for f in feedback if f["feedback"] == "like"]
    disliked = [f for f in feedback if f["feedback"] == "dislike"]

    return {
        "preferences": prefs,
        "ratings": ratings,
        "liked": liked,
        "disliked": disliked,
        "feedback": feedback,
        "watch_history": history,
        "watchlist": watchlist,
    }
