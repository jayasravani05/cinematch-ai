"""Tests for CineMatch AI database, auth, recommendation engine, and FastAPI endpoints."""

import os
import tempfile
import unittest

# Configure isolated temporary database before importing app modules
_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["CINEMATCH_DB_PATH"] = os.path.join(_TMP_DIR.name, "test_cinematch.db")
os.environ["CINEMATCH_SECRET_KEY"] = "test-secret-key-cinematch"

from fastapi.testclient import TestClient

from backend import config, database, recommender
from main import app


class TestCineMatchAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.init_db()
        recommender.load_resources()
        cls.client = TestClient(app)

    def test_01_health_and_preserved_endpoints(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["dataset_movies"], 40000)

        # Preserved TF-IDF endpoint
        r_tfidf = self.client.get("/recommend/tfidf", params={"title": "Toy Story", "top_n": 5})
        self.assertEqual(r_tfidf.status_code, 200)
        recs = r_tfidf.json()
        self.assertEqual(len(recs), 5)
        self.assertIn("title", recs[0])
        self.assertIn("score", recs[0])

        # Preserved Home & Search endpoints (work live or via local fallback)
        r_home = self.client.get("/home", params={"category": "popular", "limit": 6})
        self.assertEqual(r_home.status_code, 200)
        self.assertEqual(len(r_home.json()), 6)

        r_search = self.client.get("/tmdb/search", params={"query": "Toy Story"})
        self.assertEqual(r_search.status_code, 200)
        self.assertIn("results", r_search.json())
        self.assertGreater(len(r_search.json()["results"]), 0)

        # Preserved Movie Details & Search Bundle
        r_det = self.client.get("/movie/id/862")
        self.assertEqual(r_det.status_code, 200)
        self.assertEqual(r_det.json()["title"], "Toy Story")

        r_bundle = self.client.get(
            "/movie/search", params={"query": "Toy Story", "tfidf_top_n": 4, "genre_limit": 4}
        )
        self.assertEqual(r_bundle.status_code, 200)
        bundle = r_bundle.json()
        self.assertEqual(bundle["movie_details"]["title"], "Toy Story")
        self.assertEqual(len(bundle["tfidf_recommendations"]), 4)

    def test_02_auth_profile_and_cold_start_recommendations(self):
        # Register new user
        reg_resp = self.client.post(
            "/auth/register",
            json={
                "username": "cinephile_test",
                "email": "cine@example.com",
                "password": "securepassword123",
                "display_name": "Cine Tester",
                "favourite_genres": ["Action", "Science Fiction"],
                "preferred_languages": ["en"],
            },
        )
        self.assertEqual(reg_resp.status_code, 201)
        token = reg_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Login with username
        login_resp = self.client.post(
            "/auth/login",
            json={"identifier": "cinephile_test", "password": "securepassword123"},
        )
        self.assertEqual(login_resp.status_code, 200)

        # Cold-start personalized recommendations (no ratings/likes yet)
        p_resp = self.client.get("/recommend/personalized", params={"limit": 10}, headers=headers)
        self.assertEqual(p_resp.status_code, 200)
        pdata = p_resp.json()
        self.assertTrue(pdata["is_cold_start"])
        self.assertEqual(pdata["strategy"], "cold_start_genre_language")
        self.assertEqual(len(pdata["recommendations"]), 10)
        self.assertTrue(all(rec["explanation"] for rec in pdata["recommendations"]))

    def test_03_feedback_ratings_watchlist_and_hybrid_personalization(self):
        login_resp = self.client.post(
            "/auth/login",
            json={"identifier": "cine@example.com", "password": "securepassword123"},
        )
        token = login_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Add to watchlist
        wl_add = self.client.post(
            "/watchlist",
            json={
                "tmdb_id": 862,
                "title": "Toy Story",
                "genres": ["Animation", "Comedy", "Family"],
                "language": "en",
            },
            headers=headers,
        )
        self.assertEqual(wl_add.status_code, 200)
        self.assertEqual(wl_add.json()["item"]["status"], "planned")

        # Mark watched
        wl_patch = self.client.patch(
            "/watchlist/862", json={"watched": True}, headers=headers
        )
        self.assertEqual(wl_patch.status_code, 200)
        self.assertEqual(wl_patch.json()["item"]["status"], "watched")

        # Submit high rating for Inception (tmdb_id 27205) and dislike another movie
        rate_resp = self.client.post(
            "/ratings",
            json={
                "tmdb_id": 27205,
                "title": "Inception",
                "genres": ["Action", "Science Fiction", "Adventure"],
                "language": "en",
                "rating": 5.0,
            },
            headers=headers,
        )
        self.assertEqual(rate_resp.status_code, 200)

        like_resp = self.client.post(
            "/feedback",
            json={
                "tmdb_id": 155,
                "title": "The Dark Knight",
                "genres": ["Drama", "Action", "Crime", "Thriller"],
                "language": "en",
                "feedback": "like",
            },
            headers=headers,
        )
        self.assertEqual(like_resp.status_code, 200)

        dislike_resp = self.client.post(
            "/feedback",
            json={
                "tmdb_id": 8844,
                "title": "Jumanji",
                "genres": ["Adventure", "Fantasy", "Family"],
                "language": "en",
                "feedback": "dislike",
            },
            headers=headers,
        )
        self.assertEqual(dislike_resp.status_code, 200)

        # Personalized recommendations should switch to hybrid_tfidf_preference
        # and exclude watched (862, 27205) and disliked (8844)
        p_resp = self.client.get("/recommend/personalized", params={"limit": 12}, headers=headers)
        self.assertEqual(p_resp.status_code, 200)
        pdata = p_resp.json()
        self.assertFalse(pdata["is_cold_start"])
        self.assertEqual(pdata["strategy"], "hybrid_tfidf_preference")
        rec_ids = {r["tmdb_id"] for r in pdata["recommendations"]}
        self.assertNotIn(862, rec_ids)
        self.assertNotIn(27205, rec_ids)
        self.assertNotIn(8844, rec_ids)
        self.assertEqual(len(pdata["recommendations"]), 12)

        # Profile bundle contains all persisted records
        prof = self.client.get("/profile", headers=headers).json()
        self.assertEqual(len(prof["ratings"]), 1)
        self.assertEqual(len(prof["liked"]), 1)
        self.assertEqual(len(prof["disliked"]), 1)
        self.assertGreaterEqual(len(prof["watch_history"]), 2)
        self.assertEqual(len(prof["watchlist"]), 1)

        # Remove from watchlist
        wl_del = self.client.delete("/watchlist/862", headers=headers)
        self.assertEqual(wl_del.status_code, 200)

    def test_04_mood_discovery_all_moods(self):
        moods_resp = self.client.get("/moods")
        self.assertEqual(moods_resp.status_code, 200)
        moods = moods_resp.json()
        self.assertEqual(len(moods), 8)

        for m in moods:
            r = self.client.get("/recommend/mood", params={"mood": m["key"], "limit": 6})
            self.assertEqual(r.status_code, 200, f"Mood failed: {m['key']}")
            body = r.json()
            self.assertEqual(body["mood"]["key"], m["key"])
            self.assertGreater(len(body["recommendations"]), 0)
            self.assertTrue(all(item["explanation"] for item in body["recommendations"]))

        bad = self.client.get("/recommend/mood", params={"mood": "invalid_mood"})
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
