"""
GitHub Project Recommender — Streamlit App
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
from github_fetcher import (
    fetch_user_profile,
    fetch_user_repos,
    fetch_starred_repos,
    fetch_trending_repos,
    extract_repo_features,
)
from recommender import GitHubRecommender

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GitMatch · Project Recommender",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --bg: #0a0e1a;
    --card: #111827;
    --card2: #1a2235;
    --accent: #00d4aa;
    --accent2: #4f8ef7;
    --accent3: #f7884f;
    --text: #e2e8f0;
    --muted: #64748b;
    --border: #1e2d45;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem; }

/* Hero */
.hero {
    text-align: center;
    padding: 3rem 1rem 2rem;
}
.hero h1 {
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 60%, var(--accent3) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
}
.hero p {
    color: var(--muted);
    font-size: 1.1rem;
    font-family: 'Space Mono', monospace;
}

/* User card */
.user-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
    margin-bottom: 1.5rem;
}
.user-card img {
    width: 72px;
    height: 72px;
    border-radius: 50%;
    border: 3px solid var(--accent);
}
.user-card h2 { margin: 0; font-size: 1.3rem; }
.user-card p { margin: 0; color: var(--muted); font-size: 0.85rem; font-family: 'Space Mono', monospace; }

/* Stat chips */
.stat-row { display: flex; gap: 0.75rem; flex-wrap: wrap; margin-top: 0.5rem; }
.stat-chip {
    background: var(--card2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.3rem 0.75rem;
    font-size: 0.78rem;
    font-family: 'Space Mono', monospace;
    color: var(--accent);
}

/* Repo card */
.repo-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s;
    position: relative;
}
.repo-card:hover { border-color: var(--accent); }
.repo-rank {
    position: absolute;
    top: 1rem; right: 1.25rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: var(--muted);
}
.repo-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--accent2);
    text-decoration: none;
}
.repo-title:hover { color: var(--accent); }
.repo-desc { color: var(--muted); font-size: 0.88rem; margin: 0.3rem 0 0.75rem; }
.repo-meta { display: flex; gap: 1rem; font-family: 'Space Mono', monospace; font-size: 0.78rem; color: var(--muted); }
.lang-dot {
    display: inline-block;
    width: 10px; height: 10px;
    border-radius: 50%;
    background: var(--accent3);
    margin-right: 4px;
    vertical-align: middle;
}
.score-bar-wrap { margin-top: 0.75rem; }
.score-label { font-size: 0.72rem; color: var(--muted); font-family: 'Space Mono', monospace; margin-bottom: 2px; }
.score-bar-bg {
    background: var(--card2);
    border-radius: 4px;
    height: 6px;
    width: 100%;
}
.score-bar-fill {
    height: 6px;
    border-radius: 4px;
    background: linear-gradient(90deg, var(--accent2), var(--accent));
}
.topic-tag {
    display: inline-block;
    background: var(--card2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.15rem 0.5rem;
    font-size: 0.7rem;
    margin: 2px 2px 0 0;
    color: var(--text);
    font-family: 'Space Mono', monospace;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--card);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stTextInput input {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
}

/* Buttons */
.stButton button {
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%);
    color: #0a0e1a !important;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    cursor: pointer;
    width: 100%;
}
.stButton button:hover { opacity: 0.9; }

/* Tabs */
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
}

/* Divider */
hr { border-color: var(--border); }

/* Section header */
.section-header {
    font-size: 1.4rem;
    font-weight: 700;
    margin: 2rem 0 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--accent);
    display: inline-block;
}
</style>
""", unsafe_allow_html=True)


# ─── Helper: language color map ──────────────────────────────────────────────
LANG_COLORS = {
    "python": "#3572A5",
    "javascript": "#f1e05a",
    "typescript": "#2b7489",
    "rust": "#dea584",
    "go": "#00ADD8",
    "java": "#b07219",
    "c++": "#f34b7d",
    "c": "#555555",
    "ruby": "#701516",
    "swift": "#ffac45",
    "kotlin": "#A97BFF",
    "shell": "#89e051",
    "dockerfile": "#384d54",
    "html": "#e34c26",
    "css": "#563d7c",
    "r": "#198CE7",
    "scala": "#c22d40",
    "php": "#4F5D95",
}

def lang_color(lang: str) -> str:
    return LANG_COLORS.get((lang or "").lower(), "#64748b")


# ─── Shared CSS (injected into every components.html call) ───────────────────
SHARED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');
*{box-sizing:border-box;margin:0;padding:0;}
body{font-family:'Syne',sans-serif;background:transparent;color:#e2e8f0;}
.user-card{background:#111827;border:1px solid #1e2d45;border-radius:16px;padding:1.25rem 1.5rem;display:flex;align-items:center;gap:1.5rem;}
.user-card img{width:72px;height:72px;border-radius:50%;border:3px solid #00d4aa;flex-shrink:0;}
.user-card h2{font-size:1.2rem;font-weight:700;color:#e2e8f0;margin-bottom:2px;}
.user-card .handle{color:#64748b;font-size:0.82rem;font-family:'Space Mono',monospace;margin-bottom:4px;}
.user-card .bio{color:#94a3b8;font-size:0.83rem;margin-bottom:6px;}
.stat-row{display:flex;gap:0.6rem;flex-wrap:wrap;margin-top:6px;}
.stat-chip{background:#1a2235;border:1px solid #1e2d45;border-radius:8px;padding:3px 10px;font-size:0.75rem;font-family:'Space Mono',monospace;color:#00d4aa;}
.repo-card{background:#111827;border:1px solid #1e2d45;border-radius:14px;padding:1.1rem 1.4rem;position:relative;}
.repo-rank{position:absolute;top:0.9rem;right:1.2rem;font-family:'Space Mono',monospace;font-size:0.72rem;color:#64748b;}
.repo-title{font-size:1rem;font-weight:700;color:#4f8ef7;text-decoration:none;}
.repo-title:hover{color:#00d4aa;}
.repo-desc{color:#64748b;font-size:0.85rem;margin:4px 0 10px;}
.repo-meta{display:flex;gap:1rem;font-family:'Space Mono',monospace;font-size:0.76rem;color:#64748b;}
.lang-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:middle;}
.topic-tag{display:inline-block;background:#1a2235;border:1px solid #1e2d45;border-radius:6px;padding:2px 8px;font-size:0.68rem;margin:2px 2px 0 0;color:#e2e8f0;font-family:'Space Mono',monospace;}
.score-label{font-size:0.7rem;color:#64748b;font-family:'Space Mono',monospace;margin-bottom:2px;margin-top:8px;}
.score-bar-bg{background:#1a2235;border-radius:4px;height:6px;width:100%;}
.score-bar-fill{height:6px;border-radius:4px;}
.score-grid{display:flex;gap:1.2rem;margin-top:6px;}
.score-grid>div{flex:1;}
</style>
"""

def render_html(html_body: str, height: int):
    """Wrap html_body in a full document with shared CSS and render via components."""
    full = f"<!DOCTYPE html><html><head>{SHARED_CSS}</head><body>{html_body}</body></html>"
    components.html(full, height=height, scrolling=False)


# ─── Render a repo card ──────────────────────────────────────────────────────
def render_repo_card(row, rank: int):
    score_pct = int(row["score"] * 100)
    text_pct = int(row["text_score"] * 100)
    affinity_pct = int(row["affinity_score"] * 100)
    pop_pct = int(min(row["popularity_score"] * 100, 100))
    color = lang_color(row["language"])
    repo_url = row["url"]
    repo_name = row["name"]
    repo_desc = row["description"] if row["description"] else "<em>No description</em>"
    repo_lang = row["language"] if row["language"] else "Unknown"
    repo_stars = f"{row['stars']:,}"
    repo_forks = f"{row['forks']:,}"
    topics_html = "".join(
        f'<span class="topic-tag">{t.strip()}</span>'
        for t in (row["topics"].split(",") if row["topics"] else [])[:6]
    )
    has_topics = bool(row["topics"])

    body = f"""
    <div class="repo-card">
        <span class="repo-rank">#{rank}</span>
        <div><a class="repo-title" href="{repo_url}" target="_blank">{repo_name}</a></div>
        <p class="repo-desc">{repo_desc}</p>
        <div class="repo-meta">
            <span><span class="lang-dot" style="background:{color}"></span>{repo_lang}</span>
            <span>&#11088; {repo_stars}</span>
            <span>&#x1F374; {repo_forks}</span>
        </div>
        {"<div style='margin-top:6px'>" + topics_html + "</div>" if has_topics else ""}
        <div class="score-label">Overall Match &mdash; {score_pct}%</div>
        <div class="score-bar-bg"><div class="score-bar-fill" style="width:{score_pct}%;background:linear-gradient(90deg,#4f8ef7,#00d4aa)"></div></div>
        <div class="score-grid">
            <div>
                <div class="score-label">Text Similarity &mdash; {text_pct}%</div>
                <div class="score-bar-bg"><div class="score-bar-fill" style="width:{text_pct}%;background:#4f8ef7"></div></div>
            </div>
            <div>
                <div class="score-label">Affinity &mdash; {affinity_pct}%</div>
                <div class="score-bar-bg"><div class="score-bar-fill" style="width:{affinity_pct}%;background:#00d4aa"></div></div>
            </div>
            <div>
                <div class="score-label">Popularity &mdash; {pop_pct}%</div>
                <div class="score-bar-bg"><div class="score-bar-fill" style="width:{pop_pct}%;background:#f7884f"></div></div>
            </div>
        </div>
    </div>
    """
    # Height: base 190px + 28px if topics present
    render_html(body, height=195 + (28 if has_topics else 0))


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    username = st.text_input("GitHub Username", placeholder="e.g. torvalds")
    token = st.text_input("Personal Access Token (optional)", type="password",
                          help="Raises rate limit from 60 → 5000 req/hr")
    top_n = st.slider("Recommendations to show", 5, 30, 15)
    st.markdown("---")
    st.markdown("""
    <div style="font-family:'Space Mono',monospace;font-size:0.72rem;color:#64748b;line-height:1.8">
    <b>How it works:</b><br>
    1. Fetch your repos + starred repos<br>
    2. Build your interest profile<br>
    3. Fetch trending candidates<br>
    4. TF-IDF + Cosine Similarity<br>
    5. Language / Topic affinity<br>
    6. Rank by combined score
    </div>
    """, unsafe_allow_html=True)
    run = st.button("🔭 Find My Projects")

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>GitMatch</h1>
    <p>ML-powered GitHub project recommendations — tuned to your coding DNA</p>
</div>
""", unsafe_allow_html=True)

if not run:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#64748b;font-family:'Space Mono',monospace;font-size:0.9rem">
        Enter your GitHub username in the sidebar and click<br>
        <b style="color:#00d4aa">🔭 Find My Projects</b> to get started.
    </div>
    """, unsafe_allow_html=True)
    st.stop()

if not username.strip():
    st.error("Please enter a GitHub username.")
    st.stop()

# ─── Main Flow ───────────────────────────────────────────────────────────────
username = username.strip()
token = token.strip() or None

with st.status("🔍 Analysing your GitHub profile…", expanded=True) as status:
    st.write("Fetching user profile…")
    profile_data = fetch_user_profile(username, token)
    if not profile_data:
        st.error(f"User `{username}` not found or API rate-limited.")
        st.stop()

    st.write("Fetching your repositories…")
    raw_user_repos = fetch_user_repos(username, token)
    user_repos = [extract_repo_features(r) for r in raw_user_repos]

    st.write("Fetching starred repositories…")
    raw_starred = fetch_starred_repos(username, token)
    starred_repos = [extract_repo_features(r) for r in raw_starred]

    # Derive top languages
    langs: dict[str, int] = {}
    for r in user_repos + starred_repos:
        l = r.get("language", "")
        if l:
            langs[l] = langs.get(l, 0) + 1
    top_langs = sorted(langs, key=langs.get, reverse=True)[:5]

    st.write(f"Fetching trending repos for: {', '.join(top_langs) or 'all languages'}…")
    raw_trending = fetch_trending_repos(top_langs, token)
    trending_repos = [extract_repo_features(r) for r in raw_trending]

    st.write("Running ML recommender model…")
    existing_ids = {r["id"] for r in user_repos + starred_repos}
    recommender = GitHubRecommender()
    results_df = recommender.fit_and_recommend(
        user_repos=user_repos,
        starred_repos=starred_repos,
        candidate_repos=trending_repos,
        top_n=top_n,
        exclude_ids=existing_ids,
    )

    status.update(label="✅ Done!", state="complete")

# ─── User Profile Card ────────────────────────────────────────────────────────
avatar = profile_data.get("avatar_url", "")
name = profile_data.get("name") or username
bio = profile_data.get("bio") or ""
followers = profile_data.get("followers", 0)
following = profile_data.get("following", 0)
public_repos = profile_data.get("public_repos", 0)
location = profile_data.get("location") or ""

# Build HTML pieces separately to avoid f-string nesting issues
location_str = f" &middot; {location}" if location else ""
bio_str = f'<p class="bio">{bio}</p>' if bio else ""
lang_chips_str = "".join(f'<span class="stat-chip">{l}</span>' for l in top_langs[:4])

user_card_body = f"""
<div class="user-card">
    <img src="{avatar}" alt="avatar" />
    <div>
        <h2>{name}</h2>
        <div class="handle">@{username}{location_str}</div>
        {bio_str}
        <div class="stat-row">
            <span class="stat-chip">&#128230; {public_repos} repos</span>
            <span class="stat-chip">&#128101; {followers} followers</span>
            <span class="stat-chip">&#11088; {len(starred_repos)} starred</span>
            {lang_chips_str}
        </div>
    </div>
</div>
"""
render_html(user_card_body, height=130)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Recommendations", "📊 Analytics", "🧬 Your Profile"])

# ── Tab 1: Recommendations ────────────────────────────────────────────────────
with tab1:
    if results_df.empty:
        st.warning("No recommendations found. Try adding more starred repos or a GitHub token for a wider search.")
    else:
        st.markdown(f'<div class="section-header">Top {len(results_df)} Matches</div>', unsafe_allow_html=True)
        for rank, (_, row) in enumerate(results_df.iterrows(), start=1):
            render_repo_card(row, rank)

# ── Tab 2: Analytics ──────────────────────────────────────────────────────────
with tab2:
    if results_df.empty:
        st.info("No data to display.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Score Components")
            avg = recommender.get_score_breakdown(results_df)
            fig = go.Figure(go.Bar(
                x=list(avg.values()),
                y=["Text Similarity", "Popularity", "Language/Topic Affinity"],
                orientation="h",
                marker=dict(color=["#4f8ef7", "#f7884f", "#00d4aa"]),
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0", family="Space Mono"),
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(showgrid=False, zeroline=False, range=[0, 1]),
                yaxis=dict(showgrid=False),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Language Distribution")
            lang_counts = results_df["language"].value_counts().head(8)
            colors = [lang_color(l) for l in lang_counts.index]
            fig2 = go.Figure(go.Pie(
                labels=lang_counts.index,
                values=lang_counts.values,
                marker=dict(colors=colors),
                textfont=dict(family="Space Mono"),
                hole=0.4,
            ))
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0", family="Space Mono"),
                margin=dict(l=0, r=0, t=20, b=0),
                showlegend=True,
                legend=dict(font=dict(size=10)),
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Match Score vs. Repository Stars")
        fig3 = px.scatter(
            results_df,
            x="stars",
            y="score",
            size="forks",
            color="language",
            hover_name="name",
            hover_data={"description": True, "score": ":.3f", "stars": True},
            log_x=True,
            color_discrete_map={l: lang_color(l) for l in results_df["language"].unique()},
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.6)",
            font=dict(color="#e2e8f0", family="Space Mono"),
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis=dict(showgrid=False, title="Stars (log scale)"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45", title="Match Score"),
        )
        st.plotly_chart(fig3, use_container_width=True)

# ── Tab 3: Your Profile ───────────────────────────────────────────────────────
with tab3:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Your Top Languages")
        if langs:
            fig4 = go.Figure(go.Bar(
                x=list(langs.keys())[:10],
                y=list(langs.values())[:10],
                marker=dict(color=[lang_color(l) for l in list(langs.keys())[:10]]),
            ))
            fig4.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0", family="Space Mono"),
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor="#1e2d45", title="Repo Count"),
            )
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("No language data found.")

    with col2:
        st.markdown("#### Your Repositories")
        if user_repos:
            user_df = pd.DataFrame(user_repos)[["name", "language", "stars", "forks", "description"]].head(20)
            st.dataframe(
                user_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "stars": st.column_config.NumberColumn("⭐"),
                    "forks": st.column_config.NumberColumn("🍴"),
                }
            )
        else:
            st.info("No public repositories found.")