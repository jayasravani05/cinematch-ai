# CineMatch AI

An intelligent, full-stack movie discovery and recommendation platform combining **content-based NLP filtering (TF-IDF + cosine similarity)**, **personalized hybrid taste profiling**, **mood-based discovery**, **official trailer playback**, and **persistent user watchlists** in a dark, streaming-style interface.

---

## 1. Project Overview

**CineMatch AI** upgrades a baseline TF-IDF movie recommender into an interactive multi-user movie discovery platform powered by **FastAPI**, **SQLite**, **scikit-learn**, the **TMDB API**, and two frontend experiences:
- A custom **streaming-style Single-Page Web UI** served directly from FastAPI (`/`) with a full-bleed hero billboard, horizontal carousels, hover action overlays, live autocomplete search, and an embedded YouTube trailer modal.
- A companion **Streamlit multi-page application** (`app.py`) sharing the same backend APIs.

---

## 2. Problem Statement

Traditional movie recommendation demos rely solely on item-to-item text similarity: every user gets identical suggestions for a given title, there is no memory of likes, dislikes, ratings, or watch history, and there is no way to browse films by emotional mood.

CineMatch AI addresses these gaps by:
1. Building a **per-user taste profile** stored in SQLite across explicit preferences, ratings, likes/dislikes, and watch history.
2. Combining **TF-IDF content similarity** with **genre affinity**, **language preferences**, **negative feedback filtering**, and **quality priors** into a single explainable ranking pipeline.
3. Adding **Mood-Based Discovery** mapped to TMDB genres, keywords, and release-era filters, plus graceful local dataset fallback when external APIs are unavailable.

---

## 3. Key Features

- **Home Discovery Feeds:** Trending, Popular, Top Rated, Now Playing, and Coming Soon carousels with a dynamic featured Hero Billboard.
- **Personalized "For You" Engine:** Tailored movie rankings driven by user preferences, ratings, likes, dislikes, and watch history—with human-readable explanations on every card.
- **Discover by Mood:** 8 selectable moods (**Happy 😊**, **Sad 😔**, **Excited ⚡**, **Romantic ❤️**, **Relaxed 😌**, **Suspenseful 😱**, **Motivated 🔥**, **Nostalgic 🥹**) with language filtering and relevance-ranked results.
- **Live Autocomplete & Content Search:** Instant title suggestions paired with a details bundle containing TF-IDF similar movies and genre recommendations.
- **Official Trailer Playback:** Automatic YouTube trailer/teaser selection via TMDB `append_to_response=videos`, playable inside the movie details modal and hero banner.
- **Personal Watchlist & Ratings:** Save movies, filter by *All / To Watch / Watched*, toggle watched status, and submit `0.5–5.0 ★` ratings.
- **Offline Local Fallback:** Falls back to the indexed 45,447-movie local dataset (`df.pkl` + `movies_metadata.csv`) if `TMDB_API_KEY` is missing or TMDB is unreachable.

---

## 4. New Features Implemented

Building upon the baseline TF-IDF recommendation setup (`movies.ipynb`, `df.pkl`, `indices.pkl`, `tfidf.pkl`, `tfidf_matrix.pkl`), the following modules and capabilities were designed and implemented:

- **Modular Backend Architecture (`backend/`):** Separated configuration, SQLite persistence, authentication, Pydantic schemas, TMDB client, recommendation engine, and FastAPI routers.
- **Authentication & User Profiles:** PBKDF2-SHA256 password hashing and HMAC-SHA256 bearer token authentication (`/auth/register`, `/auth/login`, `/auth/me`).
- **User Preference & Feedback Persistence:** SQLite schema storing `users`, `user_preferences`, `movie_ratings`, `movie_feedback`, `watch_history`, and `watchlist`.
- **Hybrid Personalized Scoring & Explainability:** Positive/negative sparse TF-IDF profile vectors, dynamic vectorization (`tfidf.transform`) for newer TMDB-only titles, duplicate-title disambiguation by popularity/vote count, and natural-language recommendation explanations.
- **Mood Discovery Engine:** Configurable `MOOD_CONFIG` mapping moods to TMDB genres, thematic keywords, and classic release bounds.
- **Streaming-Inspired Web Frontend (`frontend/static/index.html`) & Upgraded Streamlit UI (`app.py`, `frontend/`):** Dark UI, trailer modal, watchlist management, and profile feedback manager.
- **Automated Integration Test Suite (`tests/test_cinematch.py`):** Verifies preserved routes, auth, cold-start behavior, hybrid personalization, exclusion rules, watchlist CRUD, and all 8 moods.

---

## 5. How the Recommendation System Works

### A. Content-Based Filtering (TF-IDF + Cosine Similarity)
- Movie metadata (`overview`, `genres`, `tagline`) from 45,447 titles in `df.pkl` is represented as an L2-normalized sparse TF-IDF matrix of shape `(45447, 50000)` (`1,560,693` non-zero entries).
- Given a seed movie, `tfidf_recommend_titles` computes cosine similarity (`tfidf_matrix @ qv.T`) and resolves duplicate movie titles (for example, multiple releases sharing the same name) by preferring the higher-popularity / higher-vote-count entry or exact `tmdb_id` match.

### B. Personalized Hybrid Recommendation Engine
For an authenticated user, `compute_personalized_recommendations` builds:
1. **Positive & Negative TF-IDF Taste Vectors:**
   - Positive signals: liked movies (`+1.0`), ratings `>= 3.5` (`(rating - 2.5) / 2.5`, plus bonus if also liked), and unrated watch history (`+0.35`).
   - Negative signals: disliked movies (`0.9`) and low ratings `<= 2.0`.
   - Movies outside the historical dataset are vectorized on the fly via `tfidf_obj.transform(title + genres)`.
2. **Genre Affinity & Language Match:** Combines explicit `favourite_genres` (`+1.0`) with implicit genre weights learned from positive and negative interactions, plus `preferred_languages` matching.
3. **Quality & Popularity Prior:** Normalized `vote_average` and `log1p(popularity)` to surface well-regarded titles.
4. **Strict Filtering:** Excludes movies already in `watch_history`, `movie_ratings`, or disliked in `movie_feedback`.
5. **Cold-Start Handling:** New users without ratings or likes receive recommendations weighted toward their selected `favourite_genres` (`0.42`), `preferred_languages` (`0.16`), TF-IDF genre-query projection (`0.22`), and quality prior (`0.20`), blended with live TMDB Discover results when configured.
6. **Explainability:** Matches each recommended candidate against the user's highest-similarity positive anchor movie and overlapping preferred genres (e.g., *"Recommended because you enjoyed similar movies like Inception and you like Action and Science Fiction movies."*).

### C. Mood-Based Discovery
Each mood in `MOOD_CONFIG` (`backend/config.py`) defines target TMDB genre IDs, thematic keywords, minimum vote counts, and optional filters (such as `release_date.lte = 2005-12-31` for **Nostalgic**). Candidates fetched via TMDB `/discover/movie` (or local dataset fallback) are ranked by:

$$\text{Mood Score} = 0.42 \cdot \text{Genre Relevance} + 0.30 \cdot \frac{\text{vote\_average}}{10} + 0.20 \cdot \text{Normalized Popularity} + \text{Keyword Bonus}$$

---

## 6. Technologies Used

- **Backend & API:** Python, FastAPI, Uvicorn, Pydantic, HTTPX
- **Machine Learning & Data:** scikit-learn (`TfidfVectorizer`), SciPy (sparse matrices), NumPy, Pandas
- **Database & Auth:** SQLite (`sqlite3`), PBKDF2-SHA256 (`hashlib`), HMAC-SHA256 signed bearer tokens
- **Frontend:** HTML5 / CSS3 / Vanilla JavaScript (served by FastAPI) & Streamlit
- **External APIs:** The Movie Database (TMDB) REST API v3 & YouTube embedded player

---

## 7. System Architecture

```mermaid
flowchart LR
    U["User Browser\n(Netflix-Style Web UI / Streamlit)"] --> API["FastAPI Gateway\n(main.py + backend/routers)"]
    API --> AUTH["Auth & Security\n(PBKDF2 + HMAC Tokens)"]
    API --> DB[("SQLite Database\ncinematch.db")]
    API --> REC["Recommendation Engine\n(backend/recommender.py)"]
    API --> TMDB["Async TMDB Client\n(backend/tmdb_client.py)"]
    REC --> TFIDF["Precomputed Artifacts\n(df.pkl, tfidf_matrix.pkl, tfidf.pkl)"]
    REC --> TMDB
    TMDB --> EXT["TMDB API v3\n(Posters, Details, Discover, Videos)"]
```

---

## 8. Project Folder Structure

```text
cinematch-ai/
├── main.py                         # FastAPI app entrypoint, lifespan & core movie routes
├── app.py                          # Streamlit multi-page UI
├── requirements.txt                # Python dependencies
├── runtime.txt                     # Python runtime specification (3.11.9)
├── .python-version                 # Python version file
├── .env.example                    # Environment variable template
├── .gitignore                      # Excludes .env, *.db, caches, virtualenvs
├── movies.ipynb                    # Preprocessing & TF-IDF artifact generation notebook
├── movies_metadata.csv             # Historical movie metadata dataset
├── df.pkl                          # Preprocessed movie dataframe (45,447 rows)
├── indices.pkl                     # Title-to-row index mapping
├── tfidf.pkl                       # Fitted TfidfVectorizer (50,000 features)
├── tfidf_matrix.pkl                # Sparse TF-IDF matrix (45447 x 50000)
├── backend/
│   ├── __init__.py
│   ├── config.py                   # Settings, genre/language maps & MOOD_CONFIG
│   ├── database.py                 # SQLite schema & CRUD persistence
│   ├── security.py                 # Password hashing & bearer token auth
│   ├── schemas.py                  # Pydantic request/response validation models
│   ├── tmdb_client.py              # Async TMDB API client & trailer extraction
│   ├── recommender.py              # TF-IDF, personalized hybrid & mood engines
│   └── routers/
│       ├── __init__.py
│       ├── auth.py                 # /auth/register, /auth/login, /auth/me
│       ├── profile.py              # /profile, /profile/preferences, /ratings, /feedback, /history
│       ├── watchlist.py            # /watchlist CRUD & watched toggle
│       └── recommendations.py      # /recommend/personalized, /recommend/mood, /moods, /meta/options
├── frontend/
│   ├── __init__.py
│   ├── api_client.py               # Authenticated HTTP client for Streamlit
│   ├── styles.py                   # Dark streaming-inspired CSS for Streamlit
│   ├── components.py               # Reusable Streamlit movie cards & action handlers
│   └── static/
│       └── index.html              # Streaming-style Single-Page Web UI
├── assets/
│   └── screenshots/                # Application screenshots for documentation
└── tests/
    ├── __init__.py
    └── test_cinematch.py           # End-to-end integration test suite
```

---

## 9. Installation and Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jayasravani05/cinematch-ai.git
   cd cinematch-ai
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 10. Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```ini
# Get a free API key from https://www.themoviedb.org/settings/api
TMDB_API_KEY=your_tmdb_api_key_here

# Long random string used to sign authentication tokens
CINEMATCH_SECRET_KEY=replace-with-a-secure-random-secret

# Optional: custom SQLite path (defaults to ./cinematch.db)
# CINEMATCH_DB_PATH=cinematch.db

# Optional: backend URL for the Streamlit frontend
CINEMATCH_API_BASE=http://127.0.0.1:8000
```

> **Note:** Never commit `.env` or real API keys to version control. If `TMDB_API_KEY` is omitted, CineMatch AI automatically falls back to the local 45,447-movie dataset (`df.pkl` and `movies_metadata.csv`).

---

## 11. How to Run the Application

### Run the FastAPI Backend + Streaming Web UI (Recommended)
```bash
uvicorn main:app --reload --port 8000
```
- **Web App:** `http://127.0.0.1:8000/`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`

### Run the Companion Streamlit UI (Optional, in a second terminal)
```bash
streamlit run app.py
```
- **Streamlit App:** `http://localhost:8501/`

### Run the Test Suite
```bash
python -m unittest discover -s tests -v
```

---

## 12. API Documentation

| Category | Method & Endpoint | Description |
| :--- | :--- | :--- |
| **System** | `GET /health` | Health status, TMDB configuration flag, dataset movie count |
| **Catalog & Search** | `GET /home?category=trending&limit=24` | `trending`, `popular`, `top_rated`, `now_playing`, `upcoming` |
| | `GET /tmdb/search?query=...&page=1` | Keyword search for autocomplete and results grid |
| | `GET /movie/id/{tmdb_id}` | Movie details, genres, language, and trailer metadata |
| | `GET /movie/id/{tmdb_id}/trailer` | Best YouTube trailer/teaser URL and embed URL |
| | `GET /movie/search?query=...` | Combined movie details, TF-IDF matches, and genre picks |
| **Recommendations** | `GET /recommend/tfidf?title=...&top_n=10` | Content-based TF-IDF cosine similarity matches |
| | `GET /recommend/genre?tmdb_id=...&limit=18` | Genre-based recommendations |
| | `GET /recommend/personalized?limit=24` | Authenticated hybrid personalized recommendations + explanations |
| | `GET /recommend/mood?mood=...&language=...` | Mood-based discovery (`happy`, `sad`, `excited`, `romantic`, `relaxed`, `suspenseful`, `motivated`, `nostalgic`) |
| | `GET /moods`, `GET /meta/options` | Mood definitions, genres, and supported languages |
| **Auth** | `POST /auth/register`, `POST /auth/login`, `GET /auth/me` | User registration, login, and token verification |
| **Profile & Feedback** | `GET /profile`, `PUT /profile/preferences` | Fetch full profile bundle; update genres, languages, display name |
| | `GET /ratings`, `POST /ratings` | List or submit `0.5–5.0` ratings (updates watch history) |
| | `GET /feedback`, `POST /feedback`, `DELETE /feedback/{tmdb_id}` | Manage `like` / `dislike` signals |
| | `GET /history`, `POST /history` | View or record watched movies |
| **Watchlist** | `GET /watchlist`, `POST /watchlist`, `PATCH /watchlist/{tmdb_id}`, `DELETE /watchlist/{tmdb_id}` | Save movies, filter by status, mark watched, and remove |

---

## 13. Screenshots

### Home & Featured Hero Billboard
![CineMatch AI Home](assets/screenshots/home.png)

### Discover by Mood
![CineMatch AI Discover by Mood](assets/screenshots/mood-discovery.png)

---

## 14. Future Improvements

- Collaborative filtering (matrix factorization / user-user embeddings) once multi-user interaction volume grows.
- External database support (PostgreSQL) and Alembic migrations for multi-instance cloud deployments.
- Background caching / Redis for TMDB poster and trailer lookups.
- Automated CI workflow (GitHub Actions) for linting and integration tests.

---

## 15. Limitations

- **Historical Local Corpus:** `df.pkl` and `movies_metadata.csv` reflect the historical 45,447-movie dataset (~up to 2017); newer titles rely on live TMDB search/discover and on-the-fly TF-IDF vectorization (`tfidf_obj.transform`) when interacted with.
- **Cold-Start Boundaries:** Personalization relies on content signals and explicit user feedback rather than collaborative filtering across other users.
- **TMDB Dependency for Live Media:** High-resolution posters, backdrops, and YouTube trailers require a valid `TMDB_API_KEY` and network access to TMDB.
- **SQLite Ephemerality on Free PaaS:** On ephemeral cloud filesystems without a mounted persistent disk, local `cinematch.db` resets across redeploys.
- **Pickle Compatibility:** Precomputed pickles (`tfidf.pkl`, `tfidf_matrix.pkl`) were serialized with `scikit-learn 1.6.1`; running under newer scikit-learn versions logs a compatibility warning and can be eliminated by regenerating the pickles from `movies.ipynb`.

---

## 16. Acknowledgements and Third-Party Attributions

- **Baseline NLP & Recommender Foundation:** Built on top of an existing TF-IDF + FastAPI + Streamlit movie recommendation starter (`movies.ipynb`, `df.pkl`, `indices.pkl`, `tfidf.pkl`, `tfidf_matrix.pkl`, and baseline `main.py` / `app.py` routes), extended into CineMatch AI with personalization, user accounts, SQLite persistence, mood discovery, trailer playback, and a new streaming-style frontend.
- **Dataset:** Uses *The Movies Dataset* (`movies_metadata.csv`), originally sourced from TMDB metadata and published on Kaggle.
- **TMDB API:** Movie posters, backdrops, live trending/popular feeds, discovery queries, and trailer metadata are provided by [The Movie Database (TMDB)](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.
- **Open-Source Libraries:** FastAPI, Uvicorn, Pydantic, scikit-learn, SciPy, Pandas, NumPy, HTTPX, Requests, python-dotenv, and Streamlit.
- **Licensing Note:** No repository-wide license file is included because the upstream dataset/starter artifacts do not specify a single unified license; please review TMDB API terms and Kaggle dataset terms before commercial redistribution.
