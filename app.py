"""
Resume-Job Matching AI Engine
Flask Backend with SQLite Database
"""

from flask import Flask, request, jsonify, render_template
import sqlite3
import json
import re
import math
import os
import io
from datetime import datetime
from collections import Counter

# ─── Scikit-learn imports ────────────────────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# FIX: removed unused `normalize` import
import numpy as np

# ─── PDF extraction ──────────────────────────────────────────────────────
try:
    import pdfplumber
    PDF_BACKEND = "pdfplumber"
except ImportError:
    try:
        from pypdf import PdfReader
        PDF_BACKEND = "pypdf"
    except ImportError:
        PDF_BACKEND = None

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB upload limit
DB_PATH = os.path.join(os.path.dirname(__file__), "resume_matcher.db")

# ═══════════════════════════════════════════════════════════════
# SKILL DICTIONARY (Domain-aware)
# ═══════════════════════════════════════════════════════════════
SKILL_DICTIONARY = {
    "programming": [
        "python", "java", "javascript", "typescript", "c++", "c#", "c",
        "ruby", "go", "golang", "rust", "swift", "kotlin", "scala",
        "r", "matlab", "php", "perl", "bash", "shell", "powershell",
        "dart", "flutter", "react native", "objective-c"
    ],
    "web": [
        "react", "reactjs", "react.js", "angular", "angularjs", "vue", "vuejs",
        "node", "nodejs", "node.js", "express", "expressjs", "django", "flask",
        "fastapi", "spring", "spring boot", "html", "css", "sass", "less",
        "tailwind", "bootstrap", "jquery", "graphql", "rest api", "restful",
        "next.js", "nuxt.js", "svelte", "webpack", "vite"
    ],
    "data_science": [
        "machine learning", "ml", "deep learning", "dl", "neural network",
        "data science", "data analysis", "data analytics", "data mining",
        "nlp", "natural language processing", "computer vision", "cv",
        "reinforcement learning", "transfer learning", "feature engineering",
        "model training", "model deployment", "mlops", "predictive modeling"
    ],
    "ml_frameworks": [
        "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "xgboost",
        "lightgbm", "catboost", "hugging face", "transformers", "bert",
        "gpt", "llm", "langchain", "spacy", "nltk", "openai", "sentence-bert",
        "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly"
    ],
    "databases": [
        "sql", "mysql", "postgresql", "postgres", "mongodb", "redis",
        "elasticsearch", "cassandra", "dynamodb", "sqlite", "oracle",
        "ms sql", "mssql", "firebase", "supabase", "neo4j", "influxdb",
        "mariadb", "nosql", "database design", "orm"
    ],
    "cloud": [
        "aws", "amazon web services", "azure", "microsoft azure", "gcp",
        "google cloud", "docker", "kubernetes", "k8s", "terraform",
        "jenkins", "ci/cd", "devops", "ansible", "chef", "puppet",
        "helm", "serverless", "lambda", "ec2", "s3", "cloudformation"
    ],
    "tools": [
        "git", "github", "gitlab", "bitbucket", "jira", "confluence",
        "slack", "agile", "scrum", "kanban", "linux", "unix",
        "vim", "vscode", "intellij", "jupyter", "notebook",
        "postman", "swagger", "figma", "tableau", "power bi"
    ],
    "soft_skills": [
        "communication", "leadership", "teamwork", "problem solving",
        "critical thinking", "time management", "adaptability",
        "collaboration", "project management", "mentoring",
        "presentation", "analytical", "creative thinking"
    ]
}

# Semantic synonym map for better matching
SYNONYMS = {
    "ml engineer": "machine learning engineer",
    "machine learning engineer": "machine learning",
    "data scientist": "data science",
    "software engineer": "software development",
    "swe": "software engineer",
    "sde": "software development engineer",
    "full stack": "full stack developer",
    "fullstack": "full stack developer",
    "react.js": "react",
    "reactjs": "react",
    "node.js": "node",
    "nodejs": "node",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "dl": "deep learning",
    "ml": "machine learning",
    "cv": "computer vision",
    "nlp": "natural language processing",
    "k8s": "kubernetes",
    "aws": "amazon web services",
    "gcp": "google cloud",
    "ci/cd": "continuous integration continuous deployment",
    "postgres": "postgresql",
    "mongo": "mongodb",
}

ALL_SKILLS = []
for category, skills in SKILL_DICTIONARY.items():
    ALL_SKILLS.extend(skills)
ALL_SKILLS = list(set(ALL_SKILLS))


# ═══════════════════════════════════════════════════════════════
# DATABASE LAYER
# ═══════════════════════════════════════════════════════════════

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    try:
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_name TEXT NOT NULL,
                job_title TEXT NOT NULL,
                resume_text TEXT NOT NULL,
                job_description TEXT NOT NULL,
                match_score REAL NOT NULL,
                tfidf_score REAL NOT NULL,
                matched_skills TEXT NOT NULL,
                missing_skills TEXT NOT NULL,
                extracted_skills TEXT NOT NULL,
                experience_score REAL NOT NULL,
                skill_coverage REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_name TEXT NOT NULL,
                job_title TEXT NOT NULL,
                job_description TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════
# NLP & AI ENGINE
# ═══════════════════════════════════════════════════════════════

def clean_text(text):
    """Clean and normalize text."""
    text = text.lower()
    # Apply synonyms
    for syn, replacement in SYNONYMS.items():
        text = re.sub(r'\b' + re.escape(syn) + r'\b', replacement, text)
    # Remove special characters but keep spaces
    text = re.sub(r'[^\w\s\.\+\#]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_skills(text):
    """Extract skills from text using keyword matching."""
    text_lower = clean_text(text)
    found_skills = {}

    for category, skills in SKILL_DICTIONARY.items():
        cat_skills = []
        for skill in skills:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, text_lower):
                cat_skills.append(skill)
        if cat_skills:
            found_skills[category] = cat_skills

    return found_skills


def extract_experience_years(text):
    """Extract years of experience for skills from resume."""
    text_lower = text.lower()
    skill_experience = {}

    # FIX: tightened skill capture group to max ~40 chars to prevent
    # greedy over-matching of whole sentences.
    patterns = [
        r'(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience\s+(?:in\s+|with\s+))?([\w\s\+\#\.]{2,40})',
        r'([\w\s\+\#\.]{2,40}?)\s*[:\-\u2013]\s*(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)',
        r'([\w\s\+\#\.]{2,40}?)\s*\((\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\)',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text_lower)
        for match in matches:
            if pattern.startswith(r'(\d'):
                years, skill = match
            else:
                skill, years = match

            years = float(years)
            skill = skill.strip()

            # Match against known skills
            for known_skill in ALL_SKILLS:
                if known_skill in skill or skill in known_skill:
                    if known_skill not in skill_experience or skill_experience[known_skill] < years:
                        skill_experience[known_skill] = years

    return skill_experience


def calculate_experience_weight(skill_experience):
    """Calculate experience-based weight score.

    FIX: Returns 0.0 (not 0.5) when no experience data is found.
    The caller (compute_match_score) redistributes weights when this
    component is absent so total scores are not silently inflated.
    """
    if not skill_experience:
        return 0.0

    total_weighted = 0
    for skill, years in skill_experience.items():
        # Log scale: 1yr=0.5, 2yr=0.65, 4yr=0.8, 8yr=1.0
        weight = min(1.0, 0.3 + 0.7 * (math.log(years + 1) / math.log(9)))
        total_weighted += weight

    return min(1.0, total_weighted / max(len(skill_experience), 1))


def tfidf_similarity(text1, text2):
    """Compute TF-IDF cosine similarity between two texts."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        stop_words='english',
        sublinear_tf=True
    )
    try:
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(score)
    except Exception:
        return 0.0


def skill_overlap_score(resume_skills_dict, jd_skills_dict):
    """Calculate skill overlap between resume and JD."""
    resume_flat = set()
    for skills in resume_skills_dict.values():
        resume_flat.update([s.lower() for s in skills])

    jd_flat = set()
    for skills in jd_skills_dict.values():
        jd_flat.update([s.lower() for s in skills])

    if not jd_flat:
        return 1.0, list(resume_flat), []

    matched = resume_flat.intersection(jd_flat)
    missing = jd_flat - resume_flat

    coverage = len(matched) / len(jd_flat) if jd_flat else 0.0
    return coverage, list(matched), list(missing)


def compute_match_score(resume_text, jd_text):
    """Main matching engine — combines multiple signals.

    Weights:
      With experience data:    TF-IDF 40% + Skill coverage 40% + Experience 20%
      Without experience data: TF-IDF 50% + Skill coverage 50%
    This prevents a free 10-point bonus for every resume that lacks
    explicit year mentions.
    """
    # 1. TF-IDF Semantic Similarity
    tfidf_score = tfidf_similarity(
        clean_text(resume_text),
        clean_text(jd_text)
    )

    # 2. Skill Extraction
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    # 3. Skill Coverage
    skill_coverage, matched_skills, missing_skills = skill_overlap_score(resume_skills, jd_skills)

    # 4. Experience Weighting
    exp_data = extract_experience_years(resume_text)
    exp_weight = calculate_experience_weight(exp_data)  # 0.0 when no data

    # 5. Composite Score (weighted ensemble)
    # FIX: when no experience data is present, redistribute the 20% weight
    # across the remaining two components instead of adding a free 0.5 bonus.
    has_exp = bool(exp_data)
    if has_exp:
        composite = (
            0.40 * tfidf_score +
            0.40 * skill_coverage +
            0.20 * exp_weight
        )
    else:
        composite = (
            0.50 * tfidf_score +
            0.50 * skill_coverage
        )

    # Normalize to percentage
    final_score = min(100, round(composite * 100, 1))

    return {
        "match_score": final_score,
        "tfidf_score": round(tfidf_score * 100, 1),
        "skill_coverage": round(skill_coverage * 100, 1),
        "experience_score": round(exp_weight * 100, 1),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "experience_data": exp_data,
    }


def get_score_label(score):
    if score >= 80: return "Excellent Match", "#00d4aa"
    if score >= 65: return "Good Match", "#4ecdc4"
    if score >= 50: return "Fair Match", "#ffd93d"
    if score >= 35: return "Weak Match", "#ff9f43"
    return "Poor Match", "#ff6b6b"


# ═══════════════════════════════════════════════════════════════
# PDF EXTRACTION HELPERS
# ═══════════════════════════════════════════════════════════════

def extract_text_from_pdf(file_bytes):
    """Extract plain text from PDF bytes using the best available backend."""
    if PDF_BACKEND == "pdfplumber":
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages.append(t)
            return "\n".join(pages)

    elif PDF_BACKEND == "pypdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                pages.append(t)
        return "\n".join(pages)

    return ""


# ═══════════════════════════════════════════════════════════════
# FLASK ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/extract-pdf", methods=["POST"])
def extract_pdf():
    """Accept a PDF file upload and return extracted text."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    f = request.files["file"]
    if not f.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported."}), 400

    if PDF_BACKEND is None:
        return jsonify({"error": "No PDF library available on server."}), 500

    try:
        raw = f.read()
        text = extract_text_from_pdf(raw)
        text = text.strip()
        if not text or len(text) < 30:
            return jsonify({"error": "Could not extract text from this PDF. It may be image-based or encrypted."}), 422

        word_count = len(text.split())
        line_count = len([l for l in text.splitlines() if l.strip()])

        return jsonify({
            "text": text,
            "word_count": word_count,
            "line_count": line_count,
            "filename": f.filename,
        })
    except Exception as e:
        return jsonify({"error": f"Failed to parse PDF: {str(e)}"}), 500


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Analyze a single resume against a job description."""
    data = request.get_json()

    candidate_name = data.get("candidate_name", "Unnamed Candidate").strip()
    job_title      = data.get("job_title", "Position").strip()
    resume_text    = data.get("resume_text", "").strip()
    jd_text        = data.get("job_description", "").strip()

    if not resume_text or not jd_text:
        return jsonify({"error": "Resume and Job Description are required."}), 400

    if len(resume_text) < 50:
        return jsonify({"error": "Resume text is too short. Please provide more details."}), 400

    result = compute_match_score(resume_text, jd_text)
    label, color = get_score_label(result["match_score"])

    # FIX: wrap DB operations in try/finally to prevent connection leaks
    conn = get_db()
    try:
        c = conn.cursor()
        c.execute("""
            INSERT INTO analyses
            (candidate_name, job_title, resume_text, job_description, match_score, tfidf_score,
             matched_skills, missing_skills, extracted_skills, experience_score, skill_coverage, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            candidate_name, job_title, resume_text, jd_text,
            result["match_score"], result["tfidf_score"],
            json.dumps(result["matched_skills"]),
            json.dumps(result["missing_skills"]),
            json.dumps(result["resume_skills"]),
            result["experience_score"],
            result["skill_coverage"],
            datetime.now().isoformat()
        ))
        analysis_id = c.lastrowid
        conn.commit()
    finally:
        conn.close()

    # FIX: removed redundant score_breakdown dict — tfidf_score, skill_coverage,
    # and experience_score are already present as top-level fields.
    return jsonify({
        "id": analysis_id,
        "candidate_name": candidate_name,
        "job_title": job_title,
        "match_score": result["match_score"],
        "score_label": label,
        "score_color": color,
        "tfidf_score": result["tfidf_score"],
        "skill_coverage": result["skill_coverage"],
        "experience_score": result["experience_score"],
        "matched_skills": result["matched_skills"],
        "missing_skills": result["missing_skills"],
        "resume_skills": result["resume_skills"],
        "jd_skills": result["jd_skills"],
        "experience_data": result["experience_data"],
    })


@app.route("/api/rank", methods=["POST"])
def rank_candidates():
    """Rank multiple candidates against a job description."""
    data = request.get_json()

    job_title  = data.get("job_title", "Position").strip()
    jd_text    = data.get("job_description", "").strip()
    candidates = data.get("candidates", [])

    if not jd_text:
        return jsonify({"error": "Job Description is required."}), 400
    if not candidates:
        return jsonify({"error": "At least one candidate is required."}), 400

    results = []
    for candidate in candidates:
        name   = candidate.get("name", "Unknown").strip()
        resume = candidate.get("resume_text", "").strip()
        if not resume:
            continue

        result = compute_match_score(resume, jd_text)
        label, color = get_score_label(result["match_score"])

        results.append({
            "name": name,
            "match_score": result["match_score"],
            "score_label": label,
            "score_color": color,
            "tfidf_score": result["tfidf_score"],
            "skill_coverage": result["skill_coverage"],
            "experience_score": result["experience_score"],
            "matched_skills": result["matched_skills"][:8],
            "missing_skills": result["missing_skills"][:5],
        })

    results.sort(key=lambda x: x["match_score"], reverse=True)

    for i, r in enumerate(results):
        r["rank"] = i + 1

    return jsonify({"rankings": results, "job_title": job_title})


@app.route("/api/history", methods=["GET"])
def history():
    """Get analysis history."""
    conn = get_db()
    try:
        c = conn.cursor()
        c.execute("""
            SELECT id, candidate_name, job_title, match_score, skill_coverage,
                   experience_score, matched_skills, missing_skills, created_at
            FROM analyses
            ORDER BY created_at DESC
            LIMIT 50
        """)
        rows = c.fetchall()
    finally:
        conn.close()

    results = []
    for row in rows:
        label, color = get_score_label(row["match_score"])
        results.append({
            "id": row["id"],
            "candidate_name": row["candidate_name"],
            "job_title": row["job_title"],
            "match_score": row["match_score"],
            "score_label": label,
            "score_color": color,
            "skill_coverage": row["skill_coverage"],
            "experience_score": row["experience_score"],
            "matched_skills_count": len(json.loads(row["matched_skills"])),
            "missing_skills_count": len(json.loads(row["missing_skills"])),
            "created_at": row["created_at"]
        })

    return jsonify({"history": results})


@app.route("/api/analysis/<int:analysis_id>", methods=["GET"])
def get_analysis(analysis_id):
    """Get a specific analysis by ID."""
    conn = get_db()
    try:
        c = conn.cursor()
        c.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,))
        row = c.fetchone()
    finally:
        conn.close()

    if not row:
        return jsonify({"error": "Analysis not found"}), 404

    label, color = get_score_label(row["match_score"])

    return jsonify({
        "id": row["id"],
        "candidate_name": row["candidate_name"],
        "job_title": row["job_title"],
        "match_score": row["match_score"],
        "score_label": label,
        "score_color": color,
        "tfidf_score": row["tfidf_score"],
        "skill_coverage": row["skill_coverage"],
        "experience_score": row["experience_score"],
        "matched_skills": json.loads(row["matched_skills"]),
        "missing_skills": json.loads(row["missing_skills"]),
        "extracted_skills": json.loads(row["extracted_skills"]),
        "created_at": row["created_at"]
    })


@app.route("/api/stats", methods=["GET"])
def stats():
    """Get dashboard stats."""
    conn = get_db()
    try:
        c = conn.cursor()

        c.execute("SELECT COUNT(*) as total FROM analyses")
        total = c.fetchone()["total"]

        c.execute("SELECT AVG(match_score) as avg_score FROM analyses")
        avg_score_row = c.fetchone()
        avg_score = round(avg_score_row["avg_score"] or 0, 1)

        c.execute("SELECT COUNT(*) as excellent FROM analyses WHERE match_score >= 80")
        excellent = c.fetchone()["excellent"]

        c.execute("SELECT candidate_name, job_title, match_score, created_at FROM analyses ORDER BY match_score DESC LIMIT 1")
        top = c.fetchone()
    finally:
        conn.close()

    return jsonify({
        "total_analyses": total,
        "avg_match_score": avg_score,
        "excellent_matches": excellent,
        "top_candidate": dict(top) if top else None
    })


@app.route("/api/delete/<int:analysis_id>", methods=["DELETE"])
def delete_analysis(analysis_id):
    conn = get_db()
    try:
        conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        conn.commit()
    finally:
        conn.close()
    return jsonify({"success": True})


# FIX: init_db() is now called at module level so it runs under any WSGI server
# (Gunicorn, uWSGI, etc.), not only when the file is run directly.
init_db()

if __name__ == "__main__":
    print("\n🚀 Resume Matcher AI Engine running at http://localhost:5000\n")
    app.run(debug=False, port=5000, host="0.0.0.0")