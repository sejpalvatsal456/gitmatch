"""
GitHub Fetcher Module
Fetches user repos, starred repos, and trending repos from GitHub API
"""

import requests
import time
from typing import Optional

GITHUB_API = "https://api.github.com"

def get_headers(token: Optional[str] = None) -> dict:
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"
    return headers


def fetch_user_repos(username: str, token: Optional[str] = None) -> list[dict]:
    """Fetch all public repos owned by the user."""
    repos = []
    page = 1
    while True:
        url = f"{GITHUB_API}/users/{username}/repos"
        r = requests.get(url, headers=get_headers(token),
                         params={"per_page": 100, "page": page, "type": "owner"})
        if r.status_code != 200:
            break
        data = r.json()
        if not data:
            break
        repos.extend(data)
        page += 1
        if len(data) < 100:
            break
    return repos


def fetch_starred_repos(username: str, token: Optional[str] = None) -> list[dict]:
    """Fetch starred repos (up to 300)."""
    repos = []
    page = 1
    while page <= 3:
        url = f"{GITHUB_API}/users/{username}/starred"
        r = requests.get(url, headers=get_headers(token),
                         params={"per_page": 100, "page": page})
        if r.status_code != 200:
            break
        data = r.json()
        if not data:
            break
        repos.extend(data)
        page += 1
        if len(data) < 100:
            break
    return repos


def fetch_user_profile(username: str, token: Optional[str] = None) -> dict:
    """Fetch user profile info."""
    url = f"{GITHUB_API}/users/{username}"
    r = requests.get(url, headers=get_headers(token))
    if r.status_code == 200:
        return r.json()
    return {}


def fetch_trending_repos(languages: list[str], token: Optional[str] = None) -> list[dict]:
    """
    Fetch popular repos by language using GitHub search API.
    For each language, gets top repos by stars created in the last 6 months.
    """
    repos = []
    seen_ids = set()
    
    # Always include language-agnostic trending
    search_targets = (languages[:5] if languages else []) + [None]

    for lang in search_targets:
        query = "stars:>500 pushed:>2024-01-01"
        if lang:
            query += f" language:{lang}"
        
        url = f"{GITHUB_API}/search/repositories"
        r = requests.get(url, headers=get_headers(token),
                         params={"q": query, "sort": "stars", "per_page": 30, "page": 1})
        
        if r.status_code == 200:
            items = r.json().get("items", [])
            for repo in items:
                if repo["id"] not in seen_ids:
                    seen_ids.add(repo["id"])
                    repos.append(repo)
        
        time.sleep(0.5)  # rate limit safety

    return repos


def extract_repo_features(repo: dict) -> dict:
    """Extract relevant features from a repo dict."""
    topics = repo.get("topics", []) or []
    return {
        "id": repo.get("id"),
        "full_name": repo.get("full_name", ""),
        "name": repo.get("name", ""),
        "description": repo.get("description", "") or "",
        "language": (repo.get("language") or "").lower(),
        "stars": repo.get("stargazers_count", 0),
        "forks": repo.get("forks_count", 0),
        "watchers": repo.get("watchers_count", 0),
        "topics": topics,
        "has_wiki": int(repo.get("has_wiki", False)),
        "has_issues": int(repo.get("has_issues", False)),
        "archived": int(repo.get("archived", False)),
        "url": repo.get("html_url", ""),
        "homepage": repo.get("homepage", "") or "",
        "open_issues": repo.get("open_issues_count", 0),
    }