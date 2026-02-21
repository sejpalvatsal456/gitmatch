"""
ML Recommender Model
Uses TF-IDF + Cosine Similarity + Content-Based Filtering
to recommend GitHub projects based on user's coding profile.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from typing import Optional


class GitHubRecommender:
    def __init__(self):
        self.tfidf = TfidfVectorizer(
            max_features=500,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        self.scaler = MinMaxScaler()
        self.is_fitted = False

    # ------------------------------------------------------------------
    # Feature Engineering
    # ------------------------------------------------------------------
    def _build_text_corpus(self, repos: list[dict]) -> list[str]:
        """Combine text fields into one document per repo."""
        docs = []
        for r in repos:
            parts = [
                r.get("name", ""),
                r.get("description", ""),
                r.get("language", ""),
                " ".join(r.get("topics", [])),
            ]
            docs.append(" ".join(p for p in parts if p))
        return docs

    def _build_numeric_matrix(self, repos: list[dict]) -> np.ndarray:
        """Build a numeric feature matrix (stars, forks, etc.)."""
        rows = []
        for r in repos:
            rows.append([
                np.log1p(r.get("stars", 0)),
                np.log1p(r.get("forks", 0)),
                np.log1p(r.get("open_issues", 0)),
                r.get("has_wiki", 0),
                r.get("has_issues", 0),
            ])
        return np.array(rows, dtype=float)

    # ------------------------------------------------------------------
    # User Profile
    # ------------------------------------------------------------------
    def _build_user_profile(
        self,
        user_repos: list[dict],
        starred_repos: list[dict],
    ) -> dict:
        """
        Summarise the user's interests into a pseudo-document + numeric vector.
        Starred repos are weighted 2x over owned repos (they signal explicit interest).
        """
        lang_weights: dict[str, float] = {}
        topic_weights: dict[str, float] = {}
        text_parts: list[str] = []

        def _process(repo_list, weight=1.0):
            for r in repo_list:
                lang = r.get("language", "")
                if lang:
                    lang_weights[lang] = lang_weights.get(lang, 0) + weight

                for t in r.get("topics", []):
                    topic_weights[t] = topic_weights.get(t, 0) + weight

                name = r.get("name", "")
                desc = r.get("description", "")
                topics_str = " ".join(r.get("topics", []))
                text_parts.append(
                    f"{name} {name} {desc} {lang} {topics_str}".strip()
                )

        _process(user_repos, weight=1.0)
        _process(starred_repos, weight=2.0)

        profile_doc = " ".join(text_parts)
        top_languages = sorted(lang_weights, key=lang_weights.get, reverse=True)[:5]
        top_topics = sorted(topic_weights, key=topic_weights.get, reverse=True)[:10]

        avg_stars = np.log1p(
            np.mean([r.get("stars", 0) for r in user_repos + starred_repos] or [0])
        )

        return {
            "profile_doc": profile_doc,
            "top_languages": top_languages,
            "top_topics": top_topics,
            "avg_log_stars": avg_stars,
            "lang_weights": lang_weights,
            "topic_weights": topic_weights,
        }

    # ------------------------------------------------------------------
    # Fit & Recommend
    # ------------------------------------------------------------------
    def fit_and_recommend(
        self,
        user_repos: list[dict],
        starred_repos: list[dict],
        candidate_repos: list[dict],
        top_n: int = 20,
        exclude_ids: Optional[set] = None,
    ) -> pd.DataFrame:
        """
        Main pipeline:
        1. Build user profile from owned + starred repos.
        2. TF-IDF encode all candidates + user profile.
        3. Cosine similarity → text score.
        4. Numeric feature boost (stars, forks).
        5. Language & topic affinity bonus.
        6. Combine scores → final ranking.
        """
        if exclude_ids is None:
            exclude_ids = set()

        # Filter candidates
        candidates = [
            r for r in candidate_repos
            if r.get("id") not in exclude_ids and not r.get("archived")
        ]
        if not candidates:
            return pd.DataFrame()

        profile = self._build_user_profile(user_repos, starred_repos)

        # ── TF-IDF similarity ────────────────────────────────────────────
        candidate_docs = self._build_text_corpus(candidates)
        all_docs = [profile["profile_doc"]] + candidate_docs  # index 0 = user

        tfidf_matrix = self.tfidf.fit_transform(all_docs)
        user_vec = tfidf_matrix[0]
        cand_vecs = tfidf_matrix[1:]

        text_scores = cosine_similarity(user_vec, cand_vecs).flatten()

        # ── Numeric features ─────────────────────────────────────────────
        num_matrix = self._build_numeric_matrix(candidates)
        if num_matrix.shape[0] > 1:
            num_matrix = self.scaler.fit_transform(num_matrix)
        # Stars column (index 0) weighted most
        num_scores = (
            0.5 * num_matrix[:, 0]  # log stars
            + 0.2 * num_matrix[:, 1]  # log forks
            + 0.1 * num_matrix[:, 3]  # has wiki
            + 0.1 * num_matrix[:, 4]  # has issues
        )

        # ── Language & topic affinity ────────────────────────────────────
        lang_weights = profile["lang_weights"]
        topic_weights = profile["topic_weights"]
        max_lw = max(lang_weights.values(), default=1)
        max_tw = max(topic_weights.values(), default=1)

        affinity_scores = np.zeros(len(candidates))
        for i, r in enumerate(candidates):
            lang = r.get("language", "")
            lang_score = lang_weights.get(lang, 0) / max_lw if lang else 0

            topic_score = 0.0
            for t in r.get("topics", []):
                topic_score += topic_weights.get(t, 0)
            if topic_weights:
                topic_score = min(topic_score / max_tw, 1.0)

            affinity_scores[i] = 0.6 * lang_score + 0.4 * topic_score

        # ── Final combined score ─────────────────────────────────────────
        final_scores = (
            0.45 * text_scores
            + 0.25 * num_scores
            + 0.30 * affinity_scores
        )

        # Build result dataframe
        rows = []
        for i, r in enumerate(candidates):
            rows.append({
                "name": r.get("full_name", r.get("name", "")),
                "description": r.get("description", ""),
                "language": r.get("language", ""),
                "stars": r.get("stars", 0),
                "forks": r.get("forks", 0),
                "topics": ", ".join(r.get("topics", [])),
                "url": r.get("url", ""),
                "text_score": round(float(text_scores[i]), 4),
                "affinity_score": round(float(affinity_scores[i]), 4),
                "popularity_score": round(float(num_scores[i]), 4),
                "score": round(float(final_scores[i]), 4),
            })

        df = pd.DataFrame(rows)
        df = df.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
        df.index += 1  # 1-based rank
        return df

    # ------------------------------------------------------------------
    # Helpers for UI
    # ------------------------------------------------------------------
    def get_score_breakdown(self, df: pd.DataFrame) -> dict:
        """Return average component scores for display."""
        return {
            "text_similarity": df["text_score"].mean(),
            "popularity": df["popularity_score"].mean(),
            "affinity": df["affinity_score"].mean(),
        }