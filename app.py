"""CineMatch AI — Personalized & Mood-Based Movie Discovery Platform."""

from typing import Any, Dict, List, Optional, Set
import streamlit as st

from frontend.api_client import DEFAULT_API_BASE, api_get, api_request
from frontend.components import (
    handle_feedback_action,
    handle_watchlist_action,
    render_movie_grid,
)
from frontend.styles import inject_cinematic_styles

TMDB_IMG = "https://image.tmdb.org/t/p/w500"

st.set_page_config(
    page_title="CineMatch AI — Watch & Discover",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_cinematic_styles()


# =============================
# SESSION STATE + ROUTING
# =============================
VALID_VIEWS = ("home", "for_you", "mood", "search", "watchlist", "profile", "details")

if "view" not in st.session_state:
    st.session_state.view = "home"
if "selected_tmdb_id" not in st.session_state:
    st.session_state.selected_tmdb_id = None
if "selected_mood" not in st.session_state:
    st.session_state.selected_mood = "happy"
if "auth_token" not in st.session_state:
    st.session_state.auth_token = None
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "api_base" not in st.session_state:
    st.session_state.api_base = DEFAULT_API_BASE

qp_view = st.query_params.get("view")
qp_id = st.query_params.get("id")
if qp_view in VALID_VIEWS:
    st.session_state.view = qp_view
if qp_id:
    try:
        st.session_state.selected_tmdb_id = int(qp_id)
        if qp_view == "details" or qp_view is None:
            st.session_state.view = "details"
    except Exception:
        pass


def goto_view(view_name: str) -> None:
    st.session_state.view = view_name
    st.query_params["view"] = view_name
    if view_name != "details" and "id" in st.query_params:
        del st.query_params["id"]
    st.rerun()


def goto_details(tmdb_id: int) -> None:
    st.session_state.view = "details"
    st.session_state.selected_tmdb_id = int(tmdb_id)
    st.query_params["view"] = "details"
    st.query_params["id"] = str(int(tmdb_id))
    st.rerun()


# =============================
# SHARED HELPERS
# =============================
def to_cards_from_tfidf_items(tfidf_items: Optional[List[dict]]) -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []
    for x in tfidf_items or []:
        tmdb = x.get("tmdb") or {}
        if tmdb.get("tmdb_id"):
            cards.append(
                {
                    "tmdb_id": tmdb["tmdb_id"],
                    "title": tmdb.get("title") or x.get("title") or "Untitled",
                    "poster_url": tmdb.get("poster_url"),
                    "release_date": tmdb.get("release_date"),
                    "vote_average": tmdb.get("vote_average"),
                    "genres": tmdb.get("genres") or [],
                    "language": tmdb.get("language"),
                }
            )
    return cards


def parse_tmdb_search_to_cards(data: Any, keyword: str, limit: int = 24):
    keyword_l = keyword.strip().lower()
    raw_items: List[Dict[str, Any]] = []

    if isinstance(data, dict) and "results" in data:
        for m in data.get("results") or []:
            title = (m.get("title") or "").strip()
            tmdb_id = m.get("id")
            if not title or not tmdb_id:
                continue
            poster_path = m.get("poster_path")
            poster_url = (
                f"{TMDB_IMG}{poster_path}"
                if poster_path
                else m.get("poster_url")
            )
            raw_items.append(
                {
                    "tmdb_id": int(tmdb_id),
                    "title": title,
                    "poster_url": poster_url,
                    "release_date": m.get("release_date", ""),
                    "vote_average": m.get("vote_average"),
                    "overview": m.get("overview"),
                    "language": m.get("original_language"),
                }
            )
    elif isinstance(data, list):
        for m in data:
            tmdb_id = m.get("tmdb_id") or m.get("id")
            title = (m.get("title") or "").strip()
            if not title or not tmdb_id:
                continue
            raw_items.append(
                {
                    "tmdb_id": int(tmdb_id),
                    "title": title,
                    "poster_url": m.get("poster_url"),
                    "release_date": m.get("release_date", ""),
                    "vote_average": m.get("vote_average"),
                    "overview": m.get("overview"),
                    "language": m.get("language") or m.get("original_language"),
                }
            )
    else:
        return [], []

    matched = [x for x in raw_items if keyword_l in x["title"].lower()]
    final_list = matched if matched else raw_items

    suggestions = []
    for x in final_list[:10]:
        year = (x.get("release_date") or "")[:4]
        label = f"{x['title']} ({year})" if year else x["title"]
        suggestions.append((label, x["tmdb_id"]))

    return suggestions, final_list[:limit]


def load_user_state_maps() -> tuple[Optional[Dict[str, Any]], Set[int], Dict[int, str], Dict[int, float]]:
    if not st.session_state.get("auth_token"):
        return None, set(), {}, {}
    profile, err = api_get("/profile", use_cache=False)
    if err or not profile:
        # Clear expired/invalid token cleanly
        if err and "401" in err:
            st.session_state.auth_token = None
            st.session_state.current_user = None
        return None, set(), {}, {}
    st.session_state.current_user = profile.get("user")
    wl_ids = {int(w["tmdb_id"]) for w in profile.get("watchlist", [])}
    fb_map = {int(f["tmdb_id"]): f["feedback"] for f in profile.get("feedback", [])}
    rating_map = {int(r["tmdb_id"]): float(r["rating"]) for r in profile.get("ratings", [])}
    return profile, wl_ids, fb_map, rating_map


def get_meta_options() -> Dict[str, Any]:
    data, err = api_get("/meta/options", use_cache=True)
    if not err and isinstance(data, dict):
        return data
    return {
        "genres": [
            "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary",
            "Drama", "Family", "Fantasy", "History", "Horror", "Music",
            "Mystery", "Romance", "Science Fiction", "Thriller", "War", "Western",
        ],
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "hi", "name": "Hindi"},
            {"code": "ta", "name": "Tamil"},
            {"code": "te", "name": "Telugu"},
            {"code": "ko", "name": "Korean"},
            {"code": "ja", "name": "Japanese"},
            {"code": "es", "name": "Spanish"},
            {"code": "fr", "name": "French"},
        ],
        "moods": [],
    }


user_profile, watchlist_ids, feedback_map, rating_map = load_user_state_maps()
meta_options = get_meta_options()


# =============================
# NETFLIX TOP NAVIGATION BAR
# =============================
nav_cols = st.columns([2.2, 1, 1, 1.3, 1, 1.1, 1.3], gap="small")
with nav_cols[0]:
    st.markdown(
        "<div class='nf-brand'>CINEMATCH<span class='nf-ai-pill'>AI</span></div>",
        unsafe_allow_html=True,
    )
top_nav_items = [
    ("home", "Home"),
    ("for_you", "For You"),
    ("mood", "Discover by Mood"),
    ("search", "Search"),
    ("watchlist", "My List"),
    ("profile", st.session_state.current_user.get("display_name", "Profile") if st.session_state.current_user else "Sign In"),
]
for idx_nav, (v_key, v_label) in enumerate(top_nav_items, start=1):
    with nav_cols[idx_nav]:
        btn_type = "primary" if st.session_state.view == v_key else "secondary"
        if st.button(v_label, key=f"top_nav_{v_key}", use_container_width=True, type=btn_type):
            goto_view(v_key)

st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)


# =============================
# SIDEBAR NAVIGATION
# =============================
with st.sidebar:
    st.markdown("<div class='nf-brand'>CINEMATCH<span class='nf-ai-pill'>AI</span></div>", unsafe_allow_html=True)
    st.caption("Personalized & Mood-Based Discovery")

    if st.session_state.current_user:
        u = st.session_state.current_user
        st.success(f"Signed in as **{u.get('display_name') or u.get('username')}**")
    else:
        st.info("Guest mode — sign in on **Sign In / Profile** for personalized picks.")

    st.markdown("---")
    nav_items = [
        ("home", "🏠 Home"),
        ("for_you", "✨ For You"),
        ("mood", "🎭 Discover by Mood"),
        ("search", "🔎 Search"),
        ("watchlist", "🔖 My List"),
        ("profile", "👤 My Profile"),
    ]
    for v_key, v_label in nav_items:
        btn_type = "primary" if st.session_state.view == v_key else "secondary"
        if st.button(v_label, key=f"nav_{v_key}", use_container_width=True, type=btn_type):
            goto_view(v_key)

    st.markdown("---")
    grid_cols = st.slider("Cards per row", 4, 7, 5)

    if st.session_state.current_user:
        if st.button("🚪 Sign Out", use_container_width=True):
            st.session_state.auth_token = None
            st.session_state.current_user = None
            st.toast("Signed out.", icon="👋")
            st.rerun()

    health_data, health_err = api_get("/health", use_cache=True)
    with st.expander("⚙️ System Status", expanded=False):
        if health_data:
            st.caption(f"API: `{st.session_state.api_base}`")
            st.caption(f"Movies indexed: `{health_data.get('dataset_movies', 0):,}`")
            tmdb_ok = health_data.get("tmdb_configured")
            st.caption(f"TMDB Live API: `{'Connected' if tmdb_ok else 'Local Fallback Mode'}`")
        else:
            st.error(f"Backend offline: {health_err}")


# =============================
# VIEW 1: HOME (NETFLIX BILLBOARD + ROWS)
# =============================
if st.session_state.view == "home":
    trending_cards, trend_err = api_get("/home", params={"category": "trending", "limit": 15}, use_cache=True)
    hero = (trending_cards or [None])[0]
    if hero:
        hero_bg = hero.get("backdrop_url") or hero.get("poster_url") or ""
        hero_year = (hero.get("release_date") or "")[:4]
        hero_rating = hero.get("vote_average")
        match_pct = min(99, int(round(float(hero_rating) * 10 + 12))) if hero_rating else 96
        overview = (hero.get("overview") or "Discover tailored recommendations and mood-curated cinema.")[:220]
        st.markdown(
            f"""
            <div class="nf-billboard" style="background-image: url('{hero_bg}');">
                <div class="nf-billboard-overlay"></div>
                <div class="nf-billboard-content">
                    <div class="nf-billboard-tag">🔥 TRENDING #1 ON CINEMATCH AI</div>
                    <h1>{hero.get('title', 'CineMatch AI')}</h1>
                    <div class="nf-billboard-meta">
                        <span class="nf-match">{match_pct}% Match</span>
                        <span>{hero_year}</span> &nbsp;•&nbsp; <span>★ {float(hero_rating):.1f}</span>
                    </div>
                    <p>{overview}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        hb1, hb2, hb3, _ = st.columns([1.2, 1.3, 1.3, 4])
        with hb1:
            if st.button("▶ More Info", type="primary", use_container_width=True, key="hero_open"):
                goto_details(int(hero["tmdb_id"]))
        with hb2:
            in_wl_hero = int(hero["tmdb_id"]) in watchlist_ids
            if st.button("✓ In My List" if in_wl_hero else "+ My List", use_container_width=True, key="hero_wl"):
                handle_watchlist_action(hero, in_watchlist=in_wl_hero)
        with hb3:
            if st.button("🎭 Mood Picker", use_container_width=True, key="hero_mood"):
                goto_view("mood")

    tab_trending, tab_popular, tab_top, tab_more = st.tabs(
        ["🔥 Trending Now", "🌟 Popular on CineMatch", "🏆 Top Rated", "🎞️ Now Playing & Coming Soon"]
    )

    with tab_trending:
        if trend_err:
            st.error(f"Could not load Trending feed: {trend_err}")
        else:
            render_movie_grid(
                trending_cards or [],
                cols=grid_cols,
                key_prefix="home_trending",
                on_open=goto_details,
                show_watchlist=True,
                show_feedback=True,
                watchlist_ids=watchlist_ids,
                feedback_map=feedback_map,
            )

    with tab_popular:
        cards, err = api_get("/home", params={"category": "popular", "limit": 15}, use_cache=True)
        if err:
            st.error(f"Could not load Popular feed: {err}")
        else:
            render_movie_grid(
                cards or [],
                cols=grid_cols,
                key_prefix="home_popular",
                on_open=goto_details,
                show_watchlist=True,
                show_feedback=True,
                watchlist_ids=watchlist_ids,
                feedback_map=feedback_map,
            )

    with tab_top:
        cards, err = api_get("/home", params={"category": "top_rated", "limit": 15}, use_cache=True)
        if err:
            st.error(f"Could not load Top Rated feed: {err}")
        else:
            render_movie_grid(
                cards or [],
                cols=grid_cols,
                key_prefix="home_top_rated",
                on_open=goto_details,
                show_watchlist=True,
                show_feedback=True,
                watchlist_ids=watchlist_ids,
                feedback_map=feedback_map,
            )

    with tab_more:
        sub_cat = st.radio(
            "Feed",
            ["now_playing", "upcoming"],
            format_func=lambda x: "Now Playing" if x == "now_playing" else "Upcoming Releases",
            horizontal=True,
        )
        cards, err = api_get("/home", params={"category": sub_cat, "limit": 15}, use_cache=True)
        if err:
            st.error(f"Could not load feed: {err}")
        else:
            render_movie_grid(
                cards or [],
                cols=grid_cols,
                key_prefix=f"home_{sub_cat}",
                on_open=goto_details,
                show_watchlist=True,
                show_feedback=True,
                watchlist_ids=watchlist_ids,
                feedback_map=feedback_map,
            )


# =============================
# VIEW 2: FOR YOU (PERSONALIZED)
# =============================
elif st.session_state.view == "for_you":
    st.markdown("## ✨ For You — Personalized Recommendations")
    st.caption(
        "Powered by your TF-IDF taste vector, favourite genres, preferred languages, ratings, and 👍/👎 feedback."
    )

    if not st.session_state.get("auth_token"):
        st.markdown(
            """
            <div class="detail-card">
                <h3>Unlock Your Personalized Movie Engine</h3>
                <p class="small-muted">Create a free CineMatch AI profile or sign in to get custom movie picks tailored to your favourite genres, languages, and ratings.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("👤 Go to Sign In / Register", type="primary"):
            goto_view("profile")
        st.stop()

    with st.spinner("Computing your personalized recommendations..."):
        data, err = api_get("/recommend/personalized", params={"limit": 20}, use_cache=False)

    if err or not data:
        st.error(f"Could not generate personalized recommendations: {err}")
        st.stop()

    summary = data.get("signal_summary", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Favourite Genres", len(summary.get("favourite_genres", [])))
    c2.metric("Movies Rated", summary.get("ratings_count", 0))
    c3.metric("Likes / Dislikes", f"{summary.get('liked_count', 0)} / {summary.get('disliked_count', 0)}")
    c4.metric("Watched", summary.get("watch_history_count", 0))

    if data.get("is_cold_start"):
        favs = summary.get("favourite_genres", [])
        if favs:
            st.info(
                f"Cold-Start Mode: Recommending from your favourite genres ({', '.join(favs)}). "
                "Like, dislike, or rate movies to unlock deep TF-IDF personalization!"
            )
        else:
            st.warning(
                "You haven't selected favourite genres or rated any movies yet. "
                "Visit **My Profile** to select your favourite genres for instant personalization."
            )

    recs = data.get("recommendations", [])
    render_movie_grid(
        recs,
        cols=grid_cols,
        key_prefix="for_you_recs",
        on_open=goto_details,
        show_feedback=True,
        show_watchlist=True,
        show_explanation=True,
        watchlist_ids=watchlist_ids,
        feedback_map=feedback_map,
    )


# =============================
# VIEW 3: DISCOVER BY MOOD
# =============================
elif st.session_state.view == "mood":
    st.markdown("## 🎭 Discover by Mood")
    st.caption("Pick how you feel right now — CineMatch AI curates and ranks films to match your vibe.")

    moods = meta_options.get("moods") or [
        {"key": "happy", "label": "Happy", "emoji": "😊", "tagline": "Uplifting stories & laughs", "genres": ["Comedy", "Family", "Animation"]},
        {"key": "sad", "label": "Sad", "emoji": "😔", "tagline": "Deeply moving dramas", "genres": ["Drama", "Romance"]},
        {"key": "excited", "label": "Excited", "emoji": "⚡", "tagline": "High-octane action & thrills", "genres": ["Action", "Adventure", "Thriller"]},
        {"key": "romantic", "label": "Romantic", "emoji": "❤️", "tagline": "Love stories & chemistry", "genres": ["Romance", "Drama"]},
        {"key": "relaxed", "label": "Relaxed", "emoji": "😌", "tagline": "Easygoing cozy picks", "genres": ["Comedy", "Family"]},
        {"key": "suspenseful", "label": "Suspenseful", "emoji": "😱", "tagline": "Twists, mystery & chills", "genres": ["Thriller", "Mystery", "Horror"]},
        {"key": "motivated", "label": "Motivated", "emoji": "🔥", "tagline": "Inspiring true stories & grit", "genres": ["Biography", "Drama", "Sport"]},
        {"key": "nostalgic", "label": "Nostalgic", "emoji": "🥹", "tagline": "Timeless classics & wonders", "genres": ["Classic Movies", "Family", "Adventure"]},
    ]

    # 4x2 mood selector grid
    for row_start in range(0, len(moods), 4):
        cols = st.columns(4, gap="small")
        for idx, mood_item in enumerate(moods[row_start : row_start + 4]):
            is_active = st.session_state.selected_mood == mood_item["key"]
            btn_type = "primary" if is_active else "secondary"
            with cols[idx]:
                if st.button(
                    f"{mood_item['emoji']} {mood_item['label']}",
                    key=f"mood_btn_{mood_item['key']}",
                    use_container_width=True,
                    type=btn_type,
                ):
                    st.session_state.selected_mood = mood_item["key"]
                    st.rerun()

    lang_choices = [("all", "All Languages")] + [
        (l["code"], l["name"]) for l in meta_options.get("languages", [])
    ]
    col_f1, col_f2 = st.columns([2, 1])
    with col_f2:
        selected_lang = st.selectbox(
            "Language filter",
            options=[c[0] for c in lang_choices],
            format_func=lambda c: dict(lang_choices).get(c, c),
            index=0,
        )

    with st.spinner("Curating mood recommendations..."):
        mood_resp, err = api_get(
            "/recommend/mood",
            params={
                "mood": st.session_state.selected_mood,
                "language": selected_lang if selected_lang != "all" else None,
                "limit": 20,
            },
            use_cache=False,
        )

    if err or not mood_resp:
        st.error(f"Could not fetch mood recommendations: {err}")
        st.stop()

    m_info = mood_resp.get("mood", {})
    with col_f1:
        genres_chips = "".join(
            [f"<span class='genre-chip'>{g}</span>" for g in m_info.get("genres", [])]
        )
        st.markdown(
            f"### {m_info.get('emoji', '')} {m_info.get('label', '')} Vibes\n"
            f"<div class='small-muted' style='margin-bottom:8px;'>{m_info.get('tagline', '')}</div>"
            f"{genres_chips}",
            unsafe_allow_html=True,
        )

    st.divider()
    render_movie_grid(
        mood_resp.get("recommendations", []),
        cols=grid_cols,
        key_prefix=f"mood_grid_{st.session_state.selected_mood}",
        on_open=goto_details,
        show_feedback=True,
        show_watchlist=True,
        show_explanation=True,
        show_overview=True,
        watchlist_ids=watchlist_ids,
        feedback_map=feedback_map,
    )


# =============================
# VIEW 4: SEARCH (WITH AUTOCOMPLETE)
# =============================
elif st.session_state.view == "search":
    st.markdown("## 🔎 Search Movies")
    st.caption("Type a movie title for instant autocomplete suggestions and TF-IDF similarity discovery.")

    typed = st.text_input(
        "Search by movie title",
        placeholder="Try: Inception, Toy Story, The Dark Knight, Interstellar...",
    )

    if not typed.strip():
        st.info("Start typing a movie title above to see live suggestions and results.")
    elif len(typed.strip()) < 2:
        st.caption("Type at least 2 characters for suggestions.")
    else:
        data, err = api_get("/tmdb/search", params={"query": typed.strip()}, use_cache=True)
        if err or data is None:
            st.error(f"Search failed: {err}")
        else:
            suggestions, cards = parse_tmdb_search_to_cards(data, typed.strip(), limit=24)
            if suggestions:
                labels = ["-- Select a movie to open --"] + [s[0] for s in suggestions]
                selected = st.selectbox("Autocomplete Suggestions", labels, index=0)
                if selected != "-- Select a movie to open --":
                    label_to_id = {s[0]: s[1] for s in suggestions}
                    goto_details(label_to_id[selected])
            else:
                st.info("No suggestions found. Try another keyword.")

            st.markdown("### Matching Results")
            render_movie_grid(
                cards,
                cols=grid_cols,
                key_prefix="search_results",
                on_open=goto_details,
                show_watchlist=True,
                show_feedback=True,
                watchlist_ids=watchlist_ids,
                feedback_map=feedback_map,
            )


# =============================
# VIEW 5: MY WATCHLIST
# =============================
elif st.session_state.view == "watchlist":
    st.markdown("## 🔖 My Watchlist")
    st.caption("Track movies you plan to watch, mark them as watched, and rate them.")

    if not st.session_state.get("auth_token"):
        st.info("Sign in on **My Profile** to manage your personal watchlist.")
        if st.button("👤 Sign In / Register", type="primary"):
            goto_view("profile")
        st.stop()

    filter_choice = st.radio(
        "Filter",
        ["all", "planned", "watched"],
        format_func=lambda x: {"all": "All Saved", "planned": "To Watch", "watched": "Watched"}[x],
        horizontal=True,
    )

    params = {"status": filter_choice} if filter_choice != "all" else None
    items, err = api_get("/watchlist", params=params, use_cache=False)
    if err:
        st.error(f"Could not load watchlist: {err}")
        st.stop()

    if not items:
        st.info("Your watchlist is empty. Browse Home, For You, or Discover by Mood to add movies!")
        st.stop()

    for idx, item in enumerate(items):
        tid = int(item["tmdb_id"])
        status_badge = "✅ Watched" if item.get("status") == "watched" else "🕒 To Watch"
        genres_str = ", ".join(item.get("genres") or []) or "—"
        year = (item.get("release_date") or "")[:4] or "—"

        st.markdown("<div class='detail-card' style='margin-bottom:12px;'>", unsafe_allow_html=True)
        c_img, c_info, c_actions = st.columns([0.9, 3.0, 2.1], gap="medium")

        with c_img:
            if item.get("poster_url"):
                st.image(item["poster_url"], use_container_width=True)
            else:
                st.markdown(
                    f"<div class='poster-placeholder'>🎬<br/>{item.get('title')}</div>",
                    unsafe_allow_html=True,
                )

        with c_info:
            st.markdown(f"### {item.get('title', 'Untitled')} ({year})")
            st.caption(f"{status_badge}  •  Genres: {genres_str}")
            if item.get("vote_average"):
                st.caption(f"TMDB Rating: ★ {float(item['vote_average']):.1f}")
            if item.get("user_rating"):
                st.success(f"Your Rating: ⭐ {item['user_rating']:.1f} / 5.0")

            b_open, b_toggle, b_del = st.columns(3)
            with b_open:
                if st.button("Open Details", key=f"wl_open_{idx}_{tid}", use_container_width=True):
                    goto_details(tid)
            with b_toggle:
                mark_watched = item.get("status") != "watched"
                lbl = "✓ Mark Watched" if mark_watched else "↩ Move to Planned"
                if st.button(lbl, key=f"wl_toggle_{idx}_{tid}", use_container_width=True):
                    _, perr = api_request("PATCH", f"/watchlist/{tid}", json_body={"watched": mark_watched})
                    if perr:
                        st.error(perr)
                    else:
                        st.toast("Updated watchlist status!", icon="✅")
                        st.rerun()
            with b_del:
                if st.button("🗑️ Remove", key=f"wl_del_{idx}_{tid}", use_container_width=True):
                    _, derr = api_request("DELETE", f"/watchlist/{tid}")
                    if derr:
                        st.error(derr)
                    else:
                        st.toast("Removed from watchlist.", icon="🗑️")
                        st.rerun()

        with c_actions:
            default_r = float(item.get("user_rating") or 4.0)
            chosen_r = st.slider(
                "Rate this movie",
                min_value=0.5,
                max_value=5.0,
                value=default_r,
                step=0.5,
                key=f"wl_rate_slider_{idx}_{tid}",
            )
            if st.button("⭐ Save Rating", key=f"wl_rate_btn_{idx}_{tid}", use_container_width=True, type="primary"):
                _, rerr = api_request(
                    "POST",
                    "/ratings",
                    json_body={
                        "tmdb_id": tid,
                        "title": item.get("title") or "Untitled",
                        "poster_url": item.get("poster_url"),
                        "genres": item.get("genres") or [],
                        "language": item.get("language"),
                        "rating": chosen_r,
                    },
                )
                if rerr:
                    st.error(rerr)
                else:
                    st.toast(f"Rated {item.get('title')} {chosen_r:.1f}★!", icon="⭐")
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


# =============================
# VIEW 6: MY PROFILE
# =============================
elif st.session_state.view == "profile":
    st.markdown("## 👤 My Profile")

    all_genres = meta_options.get("genres", [])
    lang_map = {l["code"]: l["name"] for l in meta_options.get("languages", [])}
    lang_codes = list(lang_map.keys())

    if not st.session_state.get("auth_token") or not user_profile:
        col_login, col_reg = st.columns(2, gap="large")

        with col_login:
            st.markdown("### Sign In")
            with st.form("login_form"):
                ident = st.text_input("Username or Email")
                pw = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submitted:
                    resp, err = api_request(
                        "POST",
                        "/auth/login",
                        json_body={"identifier": ident, "password": pw},
                    )
                    if err or not resp:
                        st.error(err or "Login failed.")
                    else:
                        st.session_state.auth_token = resp["access_token"]
                        st.session_state.current_user = resp["user"]
                        st.toast("Welcome back to CineMatch AI!", icon="🎬")
                        st.rerun()

        with col_reg:
            st.markdown("### Create Account")
            with st.form("register_form"):
                reg_user = st.text_input("Username", placeholder="alex_cinema")
                reg_email = st.text_input("Email", placeholder="alex@example.com")
                reg_name = st.text_input("Display Name", placeholder="Alex")
                reg_pw = st.text_input("Password (min 6 chars)", type="password")
                reg_genres = st.multiselect("Favourite Genres", all_genres, default=["Action", "Science Fiction"])
                reg_langs = st.multiselect(
                    "Preferred Languages",
                    lang_codes,
                    default=["en"],
                    format_func=lambda c: f"{lang_map.get(c, c)} ({c})",
                )
                reg_submit = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                if reg_submit:
                    resp, err = api_request(
                        "POST",
                        "/auth/register",
                        json_body={
                            "username": reg_user,
                            "email": reg_email,
                            "display_name": reg_name or reg_user,
                            "password": reg_pw,
                            "favourite_genres": reg_genres,
                            "preferred_languages": reg_langs or ["en"],
                        },
                    )
                    if err or not resp:
                        st.error(err or "Registration failed.")
                    else:
                        st.session_state.auth_token = resp["access_token"]
                        st.session_state.current_user = resp["user"]
                        st.toast("Account created! Your recommendations are ready.", icon="✨")
                        st.rerun()
        st.stop()

    # Logged-in Profile Dashboard
    u = user_profile["user"]
    prefs = user_profile.get("preferences", {})
    ratings = user_profile.get("ratings", [])
    liked = user_profile.get("liked", [])
    disliked = user_profile.get("disliked", [])
    history = user_profile.get("watch_history", [])
    watchlist = user_profile.get("watchlist", [])

    st.caption(f"@{u['username']} • {u['email']}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Ratings", len(ratings))
    m2.metric("Liked", len(liked))
    m3.metric("Disliked", len(disliked))
    m4.metric("Watched", len(history))
    m5.metric("Watchlist", len(watchlist))

    st.divider()
    st.markdown("### 🎛️ Taste Preferences")
    with st.form("prefs_form"):
        new_name = st.text_input("Display Name", value=u.get("display_name") or u["username"])
        cur_genres = [g for g in prefs.get("favourite_genres", []) if g in all_genres]
        new_genres = st.multiselect("Favourite Movie Genres", all_genres, default=cur_genres)
        cur_langs = [l for l in prefs.get("preferred_languages", ["en"]) if l in lang_codes]
        new_langs = st.multiselect(
            "Preferred Languages",
            lang_codes,
            default=cur_langs or ["en"],
            format_func=lambda c: f"{lang_map.get(c, c)} ({c})",
        )
        if st.form_submit_button("💾 Save Preferences", type="primary"):
            _, err = api_request(
                "PUT",
                "/profile/preferences",
                json_body={
                    "display_name": new_name,
                    "favourite_genres": new_genres,
                    "preferred_languages": new_langs or ["en"],
                },
            )
            if err:
                st.error(err)
            else:
                st.toast("Preferences saved! Your For You feed has been updated.", icon="✅")
                st.rerun()

    st.divider()
    t_rat, t_hist, t_fb = st.tabs(["⭐ My Ratings", "📺 Watch History", "👍/👎 Feedback"])

    with t_rat:
        if not ratings:
            st.info("No movies rated yet.")
        else:
            for r_idx, r in enumerate(ratings):
                c1, c2, c3 = st.columns([3, 1.2, 1])
                c1.write(f"**{r['title']}** — {', '.join(r.get('genres') or []) or 'Movie'}")
                c2.write(f"⭐ **{r['rating']:.1f} / 5.0**")
                if c3.button("Open", key=f"prof_rat_{r_idx}_{r['tmdb_id']}"):
                    goto_details(r["tmdb_id"])

    with t_hist:
        if not history:
            st.info("No watch history recorded yet.")
        else:
            for h_idx, h in enumerate(history):
                c1, c2, c3 = st.columns([3, 1.5, 1])
                c1.write(f"**{h['title']}**")
                c2.caption((h.get("watched_at") or "")[:10])
                if c3.button("Open", key=f"prof_hist_{h_idx}_{h['tmdb_id']}"):
                    goto_details(h["tmdb_id"])

    with t_fb:
        col_l, col_d = st.columns(2)
        with col_l:
            st.markdown("#### 👍 Liked Movies")
            if not liked:
                st.caption("None yet.")
            for l_idx, item in enumerate(liked):
                a, b = st.columns([3, 1])
                a.write(item["title"])
                if b.button("Open", key=f"prof_like_{l_idx}_{item['tmdb_id']}"):
                    goto_details(item["tmdb_id"])
        with col_d:
            st.markdown("#### 👎 Disliked Movies")
            if not disliked:
                st.caption("None yet.")
            for d_idx, item in enumerate(disliked):
                a, b = st.columns([3, 1])
                a.write(item["title"])
                if b.button("Undo", key=f"prof_dis_{d_idx}_{item['tmdb_id']}"):
                    api_request("DELETE", f"/feedback/{item['tmdb_id']}")
                    st.rerun()


# =============================
# VIEW 7: MOVIE DETAILS (PRESERVED + UPGRADED)
# =============================
elif st.session_state.view == "details":
    tmdb_id = st.session_state.selected_tmdb_id
    if not tmdb_id:
        st.warning("No movie selected.")
        if st.button("← Back to Home"):
            goto_view("home")
        st.stop()

    top_a, top_b = st.columns([3, 1])
    with top_a:
        st.markdown("## 📄 Movie Details")
    with top_b:
        if st.button("← Back to Home", use_container_width=True):
            goto_view("home")

    data, err = api_get(f"/movie/id/{tmdb_id}", use_cache=True)
    if err or not data:
        st.error(f"Could not load details: {err or 'Unknown error'}")
        st.stop()

    genre_names = [g["name"] for g in data.get("genres", []) if g.get("name")]
    movie_ctx = {
        "tmdb_id": int(tmdb_id),
        "title": data.get("title") or "Untitled",
        "poster_url": data.get("poster_url"),
        "release_date": data.get("release_date"),
        "vote_average": data.get("vote_average"),
        "genres": genre_names,
        "language": data.get("original_language") or "en",
        "user_feedback": feedback_map.get(int(tmdb_id)),
        "in_watchlist": int(tmdb_id) in watchlist_ids,
    }

    left, right = st.columns([1, 2.3], gap="large")
    with left:
        st.markdown("<div class='detail-card'>", unsafe_allow_html=True)
        if data.get("poster_url"):
            st.image(data["poster_url"], use_container_width=True)
        else:
            st.markdown(
                f"<div class='poster-placeholder'>🎬<br/>{movie_ctx['title']}</div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='detail-card'>", unsafe_allow_html=True)
        st.markdown(f"# {movie_ctx['title']}")
        release = data.get("release_date") or "—"
        lang = (data.get("original_language") or "en").upper()
        vote_avg = data.get("vote_average")
        rating_badge = f"★ {float(vote_avg):.1f}" if vote_avg else "★ —"
        st.markdown(
            f"<div class='small-muted'>Release: <b>{release}</b> &nbsp;•&nbsp; Language: <b>{lang}</b> &nbsp;•&nbsp; Rating: <b>{rating_badge}</b></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        if genre_names:
            chips = "".join([f"<span class='genre-chip'>{g}</span>" for g in genre_names])
            st.markdown(chips, unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("### Overview")
        st.write(data.get("overview") or "No overview available.")
        st.markdown("</div>", unsafe_allow_html=True)

        # Interactive Actions Bar
        st.write("")
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            in_wl = int(tmdb_id) in watchlist_ids
            if st.button(
                "✓ In Watchlist" if in_wl else "+ Add to Watchlist",
                key=f"det_wl_{tmdb_id}",
                use_container_width=True,
                type="primary" if not in_wl else "secondary",
            ):
                handle_watchlist_action(movie_ctx, in_watchlist=in_wl)
        with a2:
            if st.button("📺 Mark Watched", key=f"det_watch_{tmdb_id}", use_container_width=True):
                if not st.session_state.get("auth_token"):
                    st.toast("Sign in on My Profile to track watch history.", icon="🔒")
                else:
                    _, herr = api_request("POST", "/history", json_body=movie_ctx)
                    if herr:
                        st.error(herr)
                    else:
                        st.toast(f"Marked {movie_ctx['title']} as watched!", icon="✅")
                        st.rerun()
        with a3:
            cur_fb = feedback_map.get(int(tmdb_id))
            if st.button(
                "👍 Liked" if cur_fb == "like" else "👍 Like",
                key=f"det_like_{tmdb_id}",
                use_container_width=True,
            ):
                handle_feedback_action(movie_ctx, "like")
        with a4:
            if st.button(
                "👎 Disliked" if cur_fb == "dislike" else "👎 Dislike",
                key=f"det_dis_{tmdb_id}",
                use_container_width=True,
            ):
                handle_feedback_action(movie_ctx, "dislike")

        if st.session_state.get("auth_token"):
            rc1, rc2 = st.columns([2.5, 1])
            with rc1:
                my_r = st.slider(
                    "Your Rating (★)",
                    0.5,
                    5.0,
                    float(rating_map.get(int(tmdb_id), 4.0)),
                    0.5,
                    key=f"det_rate_slider_{tmdb_id}",
                )
            with rc2:
                st.write("")
                st.write("")
                if st.button("⭐ Submit Rating", key=f"det_rate_btn_{tmdb_id}", use_container_width=True):
                    _, rerr = api_request(
                        "POST",
                        "/ratings",
                        json_body={**movie_ctx, "rating": my_r},
                    )
                    if rerr:
                        st.error(rerr)
                    else:
                        st.toast(f"Saved {my_r:.1f}★ rating!", icon="⭐")
                        st.rerun()

    if data.get("trailer_url"):
        with st.expander("🎬 Watch Official Trailer", expanded=False):
            st.video(data["trailer_url"])
    elif data.get("backdrop_url"):
        st.write("")
        st.image(data["backdrop_url"], use_container_width=True)

    st.divider()
    st.markdown("### ✅ Similar & Related Recommendations")

    title = (data.get("title") or "").strip()
    if title:
        bundle, err2 = api_get(
            "/movie/search",
            params={"query": title, "tfidf_top_n": 10, "genre_limit": 10},
            use_cache=True,
        )
        if not err2 and bundle:
            st.markdown("#### 🔎 Similar Movies (TF-IDF Content Similarity)")
            render_movie_grid(
                to_cards_from_tfidf_items(bundle.get("tfidf_recommendations")),
                cols=grid_cols,
                key_prefix="details_tfidf",
                on_open=goto_details,
                show_watchlist=True,
                show_feedback=True,
                watchlist_ids=watchlist_ids,
                feedback_map=feedback_map,
            )

            st.markdown("#### 🎭 More Like This (Genre)")
            render_movie_grid(
                bundle.get("genre_recommendations", []),
                cols=grid_cols,
                key_prefix="details_genre",
                on_open=goto_details,
                show_watchlist=True,
                show_feedback=True,
                watchlist_ids=watchlist_ids,
                feedback_map=feedback_map,
            )
        else:
            genre_only, err3 = api_get(
                "/recommend/genre",
                params={"tmdb_id": tmdb_id, "limit": 15},
                use_cache=True,
            )
            if not err3 and genre_only:
                render_movie_grid(
                    genre_only,
                    cols=grid_cols,
                    key_prefix="details_genre_fallback",
                    on_open=goto_details,
                    show_watchlist=True,
                    show_feedback=True,
                    watchlist_ids=watchlist_ids,
                    feedback_map=feedback_map,
                )
            else:
                st.warning("No related recommendations available right now.")
