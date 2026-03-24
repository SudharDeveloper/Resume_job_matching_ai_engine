# 🎯 RecruitIQ — AI Resume Matcher

An AI-powered resume-to-job-description matching engine built with Flask, SQLite, and scikit-learn. Upload PDF resumes, paste a job description, and get an instant match score with detailed skill gap analysis.

---

## ✨ Features

- **PDF Resume Parsing** — Extracts text from uploaded PDFs via `pdfplumber` or `pypdf`
- **AI Match Scoring** — Combines TF-IDF semantic similarity, skill coverage, and experience weighting into a single composite score
- **Skill Extraction** — Domain-aware keyword matching across 8 categories (programming, web, ML, databases, cloud, tools, and more)
- **Candidate Ranking** — Rank up to 8 candidates against the same job description in one shot
- **XAI Explanations** — Human-readable breakdown of why a candidate scored the way they did
- **Analysis History** — SQLite-backed history of all analyses with delete support
- **Drag & Drop UI** — Drop PDFs directly onto upload zones; no page reloads

---

## 🛠 Tech Stack

| Layer       | Technology                                      |
|-------------|--------------------------------------------------|
| Backend     | Python 3, Flask                                  |
| ML / NLP    | scikit-learn (TF-IDF + cosine similarity), NumPy |
| PDF Parsing | pdfplumber (primary), pypdf (fallback)           |
| Database    | SQLite (via `sqlite3`)                           |
| Frontend    | Vanilla JS, CSS custom properties, Web Fonts     |

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/recruitiq.git
cd recruitiq
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install flask scikit-learn numpy pdfplumber pypdf
```

### 4. Run the server

```bash
python app.py
```

The app will be available at **http://localhost:5000**.

---

## 🗂 Project Structure

```
recruitiq/
├── app.py                  # Flask backend & AI engine
├── resume_matcher.db       # SQLite database (auto-created on first run)
└── templates/
    └── index.html          # Single-page frontend
```

---

## 🔌 API Reference

All endpoints return JSON.

### `POST /api/extract-pdf`
Accepts a multipart PDF upload and returns extracted plain text.

| Field        | Type   | Description                        |
|--------------|--------|------------------------------------|
| `file`       | File   | PDF file (max 10 MB)               |

**Response**
```json
{
  "text": "...",
  "word_count": 412,
  "line_count": 89,
  "filename": "resume.pdf"
}
```

---

### `POST /api/analyze`
Analyzes a single resume against a job description.

**Request body**
```json
{
  "candidate_name": "Arjun Sharma",
  "job_title": "Senior ML Engineer",
  "resume_text": "...",
  "job_description": "..."
}
```

**Response** includes `match_score`, `tfidf_score`, `skill_coverage`, `experience_score`, `matched_skills`, `missing_skills`, `resume_skills`, `jd_skills`, and `experience_data`.

---

### `POST /api/rank`
Ranks multiple candidates against one job description.

**Request body**
```json
{
  "job_title": "Frontend Developer",
  "job_description": "...",
  "candidates": [
    { "name": "Alice", "resume_text": "..." },
    { "name": "Bob",   "resume_text": "..." }
  ]
}
```

**Response** returns an ordered `rankings` array with per-candidate scores.

---

### `GET /api/history`
Returns the 50 most recent analyses.

### `GET /api/analysis/:id`
Returns full details for a single analysis by ID.

### `GET /api/stats`
Returns aggregate stats: total analyses, average score, excellent match count, and top candidate.

### `DELETE /api/delete/:id`
Deletes a single analysis record.

---

## 🧠 Scoring Algorithm

The composite match score is a weighted ensemble of three signals:

```
With experience data:
  Score = 0.40 × TF-IDF similarity
        + 0.40 × Skill coverage
        + 0.20 × Experience weight

Without experience data:
  Score = 0.50 × TF-IDF similarity
        + 0.50 × Skill coverage
```

**Score bands**

| Score     | Label          |
|-----------|----------------|
| ≥ 80      | Excellent Match |
| 65 – 79   | Good Match      |
| 50 – 64   | Fair Match      |
| 35 – 49   | Weak Match      |
| < 35      | Poor Match      |

Experience years are extracted via regex and weighted on a log scale (1 yr → 0.5, 8 yr → 1.0) to avoid over-penalizing candidates who don't list explicit year counts.

---

## ⚙️ Configuration

| Variable               | Default            | Description                    |
|------------------------|--------------------|--------------------------------|
| `MAX_CONTENT_LENGTH`   | 10 MB              | Maximum PDF upload size        |
| `DB_PATH`              | `resume_matcher.db`| SQLite database file path      |
| `MAX_CANDIDATES`       | 8                  | Max candidates in ranking mode |
| `port`                 | 5000               | Flask server port              |

To run on a different port:
```bash
python app.py --port 8080   # or edit app.py directly
```

---

## 🚀 Deploying with Gunicorn

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

`init_db()` is called at module level, so the database is always initialised regardless of the WSGI server used.

---

## 🔒 Known Limitations

- **Image-based PDFs** (scanned documents without a text layer) cannot be parsed. Consider adding OCR support via `pytesseract` for these cases.
- **Skill matching** is keyword-based; it does not understand context (e.g. "no experience in Python" would still match "python").
- The SQLite database is single-file and not suited for high-concurrency production deployments — migrate to PostgreSQL for scale.

---

## 📄 License

MIT License. See `LICENSE` for details.