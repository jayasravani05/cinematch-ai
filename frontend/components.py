"""Reusable Netflix-styled UI components for CineMatch AI."""

import html
from typing import Any, Callable, Dict, List, Optional
import streamlit as st

from frontend.api_client import api_request


def _safe(text: Any) -> str:
    return html.escape(str(text or ""))


def _movie_payload(m: Dict[str, Any]) -> Dict[str, Any]:
    raw_genres = m.get("genres") or []
    genres: List[str] = []
    for g in raw_genres:
        if isinstance(g, dict) and g.get("name"):
            genres.append(str(g["name"]))
        elif isinstance(g, str) and g.strip():
            genres.append(g.strip())
    return {
        "tmdb_id": int(m["tmdb_id"]),
        "title": m.get("title") or "Untitled",
        "poster_url": m.get("poster_url"),
        "release_date": m.get("release_date"),
        "vote_average": m.get("vote_average"),
        "genres": genres,
        "language": m.get("language") or m.get("original_language"),
    }


def handle_feedback_action(movie: Dict[str, Any], feedback_type: str) -> None:
    if not st.session_state.get("auth_token"):
        st.toast("Sign in on My Profile to save likes & dislikes.", icon="🔒")
        return
    current = movie.get("user_feedback")
    tid = int(movie["tmdb_id"])
    if current == feedback_type:
        _, err = api_request("DELETE", f"/feedback/{tid}")
        if err:
            st.error(err)
        else:
            st.toast(f"Removed feedback for {movie.get('title')}", icon="↩️")
            st.rerun()
        return

    payload = _movie_payload(movie)
    payload["feedback"] = feedback_type
    _, err = api_request("POST", "/feedback", json_body=payload)
    if err:
        st.error(err)
    else:
        icon = "👍" if feedback_type == "like" else "👎"
        st.toast(f"Saved {feedback_type} for {movie.get('title')}", icon=icon)
        st.rerun()


def handle_watchlist_action(movie: Dict[str, Any], in_watchlist: bool = False) -> None:
    if not st.session_state.get("auth_token"):
        st.toast("Sign in on My Profile to save movies to your List.", icon="🔒")
        return
    tid = int(movie["tmdb_id"])
    if in_watchlist:
        _, err = api_request("DELETE", f"/watchlist/{tid}")
        if err:
            st.error(err)
        else:
            st.toast(f"Removed {movie.get('title')} from My List", icon="🗑️")
            st.rerun()
    else:
        payload = _movie_payload(movie)
        _, err = api_request("POST", "/watchlist", json_body=payload)
        if err:
            st.error(err)
        else:
            st.toast(f"Added {movie.get('title')} to My List", icon="🔖")
            st.rerun()


def render_movie_grid(
    cards: List[Dict[str, Any]],
    cols: int = 5,
    key_prefix: str = "grid",
    on_open: Optional[Callable[[int], None]] = None,
    show_feedback: bool = False,
    show_watchlist: bool = False,
    show_explanation: bool = False,
    show_overview: bool = False,
    watchlist_ids: Optional[set] = None,
    feedback_map: Optional[Dict[int, str]] = None,
) -> None:
    if not cards:
        st.info("No movies to display right now.")
        return

    wl_ids = watchlist_ids or set()
    fb_map = feedback_map or {}

    rows = (len(cards) + cols - 1) // cols
    idx = 0
    for r in range(rows):
        colset = st.columns(cols, gap="small")
        for c in range(cols):
            if idx >= len(cards):
                break
            m = cards[idx]
            idx += 1

            tmdb_id = int(m.get("tmdb_id") or 0)
            title = m.get("title") or "Untitled"
            poster = m.get("poster_url")
            year = (m.get("release_date") or "")[:4] or "—"
            rating = m.get("vote_average")
            rating_str = f"★ {float(rating):.1f}" if rating else "★ —"
            match_pct = min(99, int(round(float(rating) * 10 + 12))) if rating else 92

            in_wl = bool(m.get("in_watchlist")) or (tmdb_id in wl_ids)
            user_fb = m.get("user_feedback") or fb_map.get(tmdb_id)
            m_with_state = dict(m)
            m_with_state["in_watchlist"] = in_wl
            m_with_state["user_feedback"] = user_fb

            with colset[c]:
                st.markdown("<div class='nf-card-frame'>", unsafe_allow_html=True)
                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.markdown(
                        f"<div class='poster-placeholder'>🎬<br/>{_safe(title)}</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown("<div class='nf-card-body'>", unsafe_allow_html=True)
                st.markdown(
                    f"<div class='movie-title' title='{_safe(title)}'>{_safe(title)}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='movie-meta'>"
                    f"<span><span style='color:#46D369;font-weight:700;'>{match_pct}% Match</span> • {_safe(year)}</span>"
                    f"<span class='rating-pill'>{_safe(rating_str)}</span></div>",
                    unsafe_allow_html=True,
                )

                if show_explanation and m.get("explanation"):
                    st.markdown(
                        f"<div class='explain-pill'>💡 {_safe(m['explanation'])}</div>",
                        unsafe_allow_html=True,
                    )

                if show_overview and m.get("overview"):
                    st.markdown(
                        f"<div class='overview-snippet'>{_safe(m['overview'])}</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown("</div></div>", unsafe_allow_html=True)

                if show_feedback and show_watchlist:
                    b1, b2, b3, b4 = st.columns([2, 1.3, 1, 1], gap="small")
                    with b1:
                        if st.button("▶", key=f"{key_prefix}_open_{r}_{c}_{idx}_{tmdb_id}", help="Open details", use_container_width=True):
                            if on_open and tmdb_id:
                                on_open(tmdb_id)
                    with b2:
                        wl_label = "✓" if in_wl else "+"
                        if st.button(wl_label, key=f"{key_prefix}_wl_{r}_{c}_{idx}_{tmdb_id}", help="Add/Remove My List", use_container_width=True):
                            handle_watchlist_action(m_with_state, in_watchlist=in_wl)
                    with b3:
                        like_label = "👍✓" if user_fb == "like" else "👍"
                        if st.button(like_label, key=f"{key_prefix}_like_{r}_{c}_{idx}_{tmdb_id}", use_container_width=True):
                            handle_feedback_action(m_with_state, "like")
                    with b4:
                        dis_label = "👎✓" if user_fb == "dislike" else "👎"
                        if st.button(dis_label, key=f"{key_prefix}_dis_{r}_{c}_{idx}_{tmdb_id}", use_container_width=True):
                            handle_feedback_action(m_with_state, "dislike")
                elif show_watchlist:
                    b1, b2 = st.columns([1.4, 1], gap="small")
                    with b1:
                        if st.button("▶ Open", key=f"{key_prefix}_open_{r}_{c}_{idx}_{tmdb_id}", use_container_width=True):
                            if on_open and tmdb_id:
                                on_open(tmdb_id)
                    with b2:
                        wl_label = "✓ List" if in_wl else "+ List"
                        if st.button(wl_label, key=f"{key_prefix}_wl_{r}_{c}_{idx}_{tmdb_id}", use_container_width=True):
                            handle_watchlist_action(m_with_state, in_watchlist=in_wl)
                else:
                    if st.button("▶ Open", key=f"{key_prefix}_open_{r}_{c}_{idx}_{tmdb_id}", use_container_width=True):
                        if on_open and tmdb_id:
                            on_open(tmdb_id)
