# 🔭 GitMatch — GitHub Project Recommender

A machine learning app that analyses your GitHub profile and recommends open-source projects you'll love.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

### 3. Open in browser
Navigate to `http://localhost:8501`

---

## 📐 How It Works

### Step 1 — Data Collection
- **Your Repos**: Fetches all public repos you own via GitHub API
- **Starred Repos**: Fetches up to 300 repos you've starred (weighted 2× — stronger interest signal)
- **Trending Candidates**: Searches GitHub for popular repos (500+ stars, recent activity) in your top languages

### Step 2 — Feature Engineering
| Feature Type | Details |
|---|---|
| Text | repo name + description + language + topics → TF-IDF document |
| Numeric | log(stars), log(forks), open issues, has_wiki, has_issues |
| Language | weighted frequency from your profile |
| Topics | weighted frequency from your profile |

### Step 3 — User Profile Building
Your interest profile is a weighted combination of:
- Text from all your owned repos (weight 1×)
- Text from all your starred repos (weight 2×)
- Top languages derived from repo counts
- Top topics derived from repo metadata

### Step 4 — Scoring (ML Pipeline)
```
final_score = 0.45 × text_similarity
            + 0.25 × popularity_score
            + 0.30 × affinity_score
```

- **Text Similarity**: TF-IDF vectorization → cosine similarity between your profile document and each candidate
- **Popularity Score**: MinMax-scaled numeric features (stars dominate at 50%)
- **Affinity Score**: Language match (60%) + Topic overlap (40%) vs your profile weights

### Step 5 — Ranking & Display
Results ranked by `final_score`. Each recommendation shows:
- Match score breakdown (text / affinity / popularity bars)
- Stars, forks, language, topics
- Direct link to the repo

---

## ⚙️ Configuration

| Setting | Description |
|---|---|
| **GitHub Username** | Any public GitHub username |
| **Personal Access Token** | Optional but recommended — raises rate limit from 60 → 5,000 req/hr |
| **Top N** | How many recommendations to display (5–30) |

### Getting a GitHub Token
1. Go to https://github.com/settings/tokens
2. Click **Generate new token (classic)**
3. Select `public_repo` scope
4. Copy and paste into the app

---

## 📁 Project Structure
```
github-recommender/
├── app.py              # Streamlit UI
├── recommender.py      # ML model (TF-IDF + cosine similarity)
├── github_fetcher.py   # GitHub API data fetching
├── requirements.txt    # Dependencies
└── README.md
```

---

## 🧠 Model Details

### TF-IDF Vectorizer
- `max_features=500` — top 500 most informative terms
- `ngram_range=(1,2)` — unigrams and bigrams
- `stop_words='english'` — removes common words

### Cosine Similarity
Measures angle between your profile vector and each candidate vector. A score of 1.0 = identical, 0.0 = completely unrelated.

### MinMaxScaler
Normalises numeric features (stars, forks, etc.) to [0, 1] so they're comparable.

---

## 📊 Analytics Dashboard
- **Score Components**: Average contribution of each score type
- **Language Distribution**: Pie chart of recommended repos by language
- **Score vs Stars Scatter**: Visualise match quality against repo popularity
- **Your Profile**: Your repos table + language breakdown bar chart