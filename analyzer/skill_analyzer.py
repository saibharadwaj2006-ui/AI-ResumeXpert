"""
Skill & Job Description Requirement Analyzer
=============================================
Detects technical/soft skills, extracts domain keywords and role requirements
from both Resumes and Job Descriptions, and computes skill-gap matrices.
"""

import re
from collections import Counter
from typing import Dict, List, Set, Tuple


SKILLS_DATABASE = {
    "Programming Languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
        "rust", "kotlin", "swift", "ruby", "php", "scala", "r", "matlab", "dart",
        "perl", "shell", "bash", "powershell", "vba", "sql"
    ],
    "Web Frontend": [
        "html", "html5", "css", "css3", "react", "reactjs", "react.js", "vue", "vuejs",
        "vue.js", "angular", "angularjs", "svelte", "nextjs", "next.js", "nuxtjs",
        "gatsby", "bootstrap", "tailwind", "tailwindcss", "sass", "scss", "jquery",
        "webpack", "vite", "redux", "framer motion"
    ],
    "Web Backend": [
        "django", "flask", "fastapi", "node", "nodejs", "node.js", "express",
        "expressjs", "express.js", "spring", "spring boot", "laravel", "rails",
        "ruby on rails", "asp.net", ".net", "fastify", "nestjs", "graphql",
        "rest", "restful", "rest api", "microservices", "grpc", "celery"
    ],
    "Databases & Caching": [
        "mysql", "postgresql", "postgres", "sqlite", "mongodb", "redis",
        "cassandra", "dynamodb", "oracle", "mssql", "sql server", "elasticsearch",
        "neo4j", "firebase", "supabase", "nosql", "mariadb", "sqlalchemy", "prisma"
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s",
        "terraform", "ansible", "jenkins", "ci/cd", "github actions", "gitlab ci",
        "heroku", "vercel", "netlify", "linux", "nginx", "apache", "prometheus",
        "grafana", "render"
    ],
    "Machine Learning & AI": [
        "machine learning", "deep learning", "neural network", "nlp",
        "natural language processing", "computer vision", "tensorflow", "pytorch",
        "keras", "scikit-learn", "sklearn", "pandas", "numpy", "matplotlib",
        "seaborn", "hugging face", "transformers", "llm", "llms", "rag",
        "langchain", "langgraph", "openai", "gemini", "generative ai",
        "faiss", "pinecone", "chromadb", "vector database", "prompt engineering"
    ],
    "Data & Analytics": [
        "data analysis", "data science", "data engineering", "etl", "tableau",
        "power bi", "excel", "hadoop", "spark", "pyspark", "kafka", "airflow",
        "dbt", "snowflake", "bigquery", "looker", "jupyter"
    ],
    "Testing & Quality": [
        "pytest", "unittest", "jest", "cypress", "playwright", "selenium",
        "tdd", "unit testing", "integration testing", "postman", "swagger"
    ],
    "Version Control & Collaboration": [
        "git", "github", "gitlab", "bitbucket", "jira", "confluence",
        "trello", "agile", "scrum", "kanban", "devops"
    ],
    "Mobile Development": [
        "android", "ios", "react native", "flutter", "xamarin", "ionic",
        "mobile development"
    ],
    "Security & Auth": [
        "cybersecurity", "penetration testing", "owasp", "ssl", "tls",
        "encryption", "oauth", "oauth2", "jwt", "rbac", "sso", "firewall"
    ],
    "Soft Skills": [
        "leadership", "communication", "problem solving", "teamwork",
        "collaboration", "project management", "time management", "mentoring",
        "stakeholder management", "cross-functional", "analytical", "critical thinking"
    ],
}

# Canonicalize aliases so "reactjs" and "react" don't double-count or miss matches
SKILL_ALIASES = {
    "reactjs": "react",
    "react.js": "react",
    "vuejs": "vue",
    "vue.js": "vue",
    "angularjs": "angular",
    "nextjs": "next.js",
    "nodejs": "node.js",
    "node": "node.js",
    "expressjs": "express",
    "express.js": "express",
    "golang": "go",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "google cloud": "gcp",
    "sklearn": "scikit-learn",
    "tailwindcss": "tailwind",
    "html5": "html",
    "css3": "css",
    "restful": "rest api",
    "rest": "rest api",
    "llms": "llm",
    "natural language processing": "nlp",
    "oauth2": "oauth",
}

DISPLAY_OVERRIDES = {
    "sql": "SQL",
    "aws": "AWS",
    "gcp": "GCP",
    "nlp": "NLP",
    "llm": "LLM",
    "rag": "RAG",
    "etl": "ETL",
    "jwt": "JWT",
    "owasp": "OWASP",
    "rbac": "RBAC",
    "sso": "SSO",
    "ssl": "SSL",
    "tls": "TLS",
    "tdd": "TDD",
    "ci/cd": "CI/CD",
    "rest api": "REST API",
    "fastapi": "FastAPI",
    "postgresql": "PostgreSQL",
    "mongodb": "MongoDB",
    "mysql": "MySQL",
    "sqlite": "SQLite",
    "nosql": "NoSQL",
    "graphql": "GraphQL",
    "typescript": "TypeScript",
    "javascript": "JavaScript",
    "node.js": "Node.js",
    "next.js": "Next.js",
    "asp.net": "ASP.NET",
    ".net": ".NET",
    "c++": "C++",
    "c#": "C#",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "Scikit-learn",
    "pyspark": "PySpark",
    "numpy": "NumPy",
    "github": "GitHub",
    "gitlab": "GitLab",
    "github actions": "GitHub Actions",
    "gitlab ci": "GitLab CI",
    "power bi": "Power BI",
    "openai": "OpenAI",
    "ios": "iOS",
    "php": "PHP",
    "html": "HTML",
    "css": "CSS",
    "grpc": "gRPC",
    "faiss": "FAISS",
    "chromadb": "ChromaDB",
    "sqlalchemy": "SQLAlchemy",
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "should", "could",
    "can", "may", "might", "must", "shall", "that", "this", "these", "those",
    "it", "its", "they", "them", "their", "we", "our", "you", "your", "he", "she",
    "who", "which", "what", "when", "where", "why", "how", "all", "any", "both",
    "each", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "just", "about", "into", "over",
    "after", "before", "between", "through", "during", "above", "below", "up",
    "down", "out", "off", "under", "again", "further", "then", "once", "here",
    "there", "also", "well", "including", "using", "based", "work", "working",
    "role", "team", "company", "candidate", "position", "job", "description",
    "responsibilities", "requirements", "preferred", "required", "qualifications",
    "experience", "years", "year", "plus", "strong", "excellent", "good", "ability",
    "skills", "knowledge", "understanding", "familiarity", "proficiency", "build",
    "building", "looking", "seeking", "join", "ideal", "help", "support", "ensure",
    "across", "within", "related", "degree", "bachelor", "master", "etc", "need",
}

ALL_SKILLS_FLAT: Dict[str, str] = {}
for _category, _skills in SKILLS_DATABASE.items():
    for _skill in _skills:
        ALL_SKILLS_FLAT[_skill.lower()] = _category


def normalize_text(text: str) -> str:
    """Lowercase and normalize whitespace for matching."""
    return re.sub(r"\s+", " ", (text or "").lower().strip())


def canonicalize_skill(skill: str) -> str:
    """Map aliases to canonical lowercase skill names."""
    s = skill.lower().strip()
    return SKILL_ALIASES.get(s, s)


def format_skill_name(skill: str) -> str:
    """Format canonical skill name for clean UI display."""
    s = canonicalize_skill(skill)
    if s in DISPLAY_OVERRIDES:
        return DISPLAY_OVERRIDES[s]
    return s.title()


def _skill_pattern(skill: str) -> str:
    """
    Build a boundary-safe regex pattern so e.g. 'java' does not match 'javascript'
    and 'c++' / '.net' / 'ci/cd' still match accurately.
    """
    escaped = re.escape(skill)
    return rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"


def detect_skills(text: str) -> Dict:
    """
    Scan text (resume or JD) for known skills with boundary-safe matching
    and alias canonicalization.
    """
    if not text:
        return {
            "all_skills": [],
            "canonical_skills": [],
            "by_category": {},
            "skill_count": 0,
            "top_skills": [],
            "frequency": {},
        }

    normalized = normalize_text(text)
    found: Dict[str, str] = {}       # canonical_skill -> category
    frequencies: Dict[str, int] = {} # canonical_skill -> match count

    for raw_skill, category in ALL_SKILLS_FLAT.items():
        pattern = _skill_pattern(raw_skill)
        matches = re.findall(pattern, normalized)
        if matches:
            canon = canonicalize_skill(raw_skill)
            # Use category of canonical skill if it exists in flat DB
            canon_category = ALL_SKILLS_FLAT.get(canon, category)
            found[canon] = canon_category
            frequencies[canon] = frequencies.get(canon, 0) + len(matches)

    by_category: Dict[str, List[str]] = {}
    for canon_skill, category in found.items():
        by_category.setdefault(category, []).append(format_skill_name(canon_skill))

    for category in by_category:
        by_category[category].sort()

    high_value_skills = {
        "python", "javascript", "typescript", "react", "node.js", "django",
        "fastapi", "sql", "postgresql", "aws", "docker", "kubernetes",
        "machine learning", "tensorflow", "pytorch", "java", "spring boot",
        "mongodb", "rag", "llm"
    }

    top_skills = [
        format_skill_name(s) for s in found.keys() if s in high_value_skills
    ]
    all_formatted = sorted(format_skill_name(s) for s in found.keys())

    return {
        "all_skills": all_formatted,
        "canonical_skills": sorted(found.keys()),
        "by_category": by_category,
        "skill_count": len(found),
        "top_skills": top_skills[:12],
        "frequency": frequencies,
    }


def detect_resume_sections(resume_text: str) -> Dict[str, bool]:
    """Detect standard resume sections for formatting & completeness audit."""
    text_lower = (resume_text or "").lower()

    return {
        "contact_info": bool(
            re.search(r"(@|linkedin\.com|github\.com|gitlab\.com|\+?\d[\d\s\-().]{7,}\d|email|phone)", text_lower)
        ),
        "summary_objective": bool(
            re.search(r"(?:^|\n|\b)(professional summary|summary|career objective|objective|profile|about me)\b", text_lower)
        ),
        "experience_work": bool(
            re.search(r"(?:^|\n|\b)(work experience|professional experience|experience|employment|work history|internship)\b", text_lower)
        ),
        "education": bool(
            re.search(r"(?:^|\n|\b)(education|academic|degree|university|college|b\.?tech|m\.?tech|b\.?sc|m\.?sc|bachelor|master)\b", text_lower)
        ),
        "skills_section": bool(
            re.search(r"(?:^|\n|\b)(technical skills|skills|core competencies|technologies|tech stack|expertise)\b", text_lower)
        ),
        "projects": bool(
            re.search(r"(?:^|\n|\b)(projects|personal projects|academic projects|key projects|portfolio)\b", text_lower)
        ),
        "certifications": bool(
            re.search(r"(?:^|\n|\b)(certifications?|certified|credentials?|licenses?)\b", text_lower)
        ),
        "achievements": bool(
            re.search(r"(?:^|\n|\b)(achievements?|awards?|honors?|recognition|accomplishments?)\b", text_lower)
        ),
    }


def extract_domain_keywords(text: str, limit: int = 35) -> List[str]:
    """
    Extract meaningful single-word technical/domain keywords (excluding stopwords)
    from text so JD matching covers domain terms even outside the fixed skill catalog.
    """
    if not text:
        return []
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.\-/]{1,}", text.lower())
    cleaned = []
    for tok in tokens:
        tok = tok.strip(".-/")
        if len(tok) < 3 or tok in STOPWORDS or tok.isdigit():
            continue
        cleaned.append(tok)

    counts = Counter(cleaned)
    return [word for word, _ in counts.most_common(limit)]


def extract_jd_requirements(jd_text: str) -> Dict:
    """
    Extract structured requirements from a Job Description:
      - skills_data (cataloged skills + frequencies)
      - required_section_skills (skills appearing near 'required'/'must have')
      - domain_keywords (top meaningful terms)
      - role_title_terms (inferred role/seniority tokens from JD opening)
    """
    skills_data = detect_skills(jd_text)
    domain_keywords = extract_domain_keywords(jd_text, limit=30)

    # Identify required/must-have lines to boost skill priority
    required_skills: Set[str] = set()
    for line in (jd_text or "").splitlines():
        line_lower = line.lower()
        if any(marker in line_lower for marker in ["required", "must have", "must-have", "mandatory", "essential", "core"]):
            line_skills = detect_skills(line)
            required_skills.update(line_skills["canonical_skills"])

    # Infer target role title keywords from first 3 non-empty lines
    first_lines = " ".join(
        [ln.strip() for ln in (jd_text or "").splitlines() if ln.strip()][:3]
    ).lower()
    role_tokens = [
        tok for tok in re.findall(r"[a-zA-Z0-9+#.-]{2,}", first_lines)
        if tok not in STOPWORDS
    ][:12]

    return {
        "skills_data": skills_data,
        "required_skills": required_skills,
        "domain_keywords": domain_keywords,
        "role_tokens": role_tokens,
    }


def compare_resume_and_jd_skills(resume_text: str, jd_text: str) -> Dict:
    """
    Compare Resume skills and keywords against a Job Description, returning
    matched skills and prioritized missing skill gaps.
    """
    resume_skills_data = detect_skills(resume_text)
    jd_reqs = extract_jd_requirements(jd_text)
    jd_skills_data = jd_reqs["skills_data"]

    resume_canon = set(resume_skills_data["canonical_skills"])
    jd_canon = set(jd_skills_data["canonical_skills"])
    jd_freqs = jd_skills_data["frequency"]
    required_skills = jd_reqs["required_skills"]

    matched_canon = sorted(resume_canon & jd_canon)
    missing_canon = sorted(jd_canon - resume_canon)
    extra_canon = sorted(resume_canon - jd_canon)

    # Prioritize missing skills by:
    # 1. Appears in required/must-have lines
    # 2. Frequency in JD
    # 3. Technical category weight (non-soft skill)
    def _priority_score(skill: str) -> Tuple[int, int, int]:
        is_req = 1 if skill in required_skills else 0
        freq = jd_freqs.get(skill, 1)
        cat = ALL_SKILLS_FLAT.get(skill, "")
        is_tech = 0 if cat == "Soft Skills" else 1
        return (is_req, freq, is_tech)

    missing_sorted = sorted(missing_canon, key=_priority_score, reverse=True)

    missing_with_priority = []
    for skill in missing_sorted:
        req = skill in required_skills
        freq = jd_freqs.get(skill, 1)
        priority = "High" if (req or freq >= 2) else ("Medium" if ALL_SKILLS_FLAT.get(skill) != "Soft Skills" else "Low")
        missing_with_priority.append({
            "skill": format_skill_name(skill),
            "canonical": skill,
            "category": ALL_SKILLS_FLAT.get(skill, "Domain"),
            "priority": priority,
            "mentions_in_jd": freq,
        })

    # Domain keyword overlap (covers terms beyond the fixed skill catalog)
    resume_norm = normalize_text(resume_text)
    jd_keywords = jd_reqs["domain_keywords"]
    matched_keywords = [
        kw for kw in jd_keywords if re.search(_skill_pattern(kw), resume_norm)
    ]
    missing_keywords = [kw for kw in jd_keywords if kw not in matched_keywords]

    total_jd_skills = len(jd_canon)
    skill_overlap_pct = (
        round((len(matched_canon) / total_jd_skills) * 100, 1)
        if total_jd_skills > 0
        else 0.0
    )

    return {
        "resume_skills_data": resume_skills_data,
        "jd_skills_data": jd_skills_data,
        "jd_requirements": jd_reqs,
        "matched_skills": [format_skill_name(s) for s in matched_canon],
        "matched_canonical": matched_canon,
        "missing_skills": [item["skill"] for item in missing_with_priority],
        "missing_skills_detailed": missing_with_priority,
        "extra_resume_skills": [format_skill_name(s) for s in extra_canon],
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "skill_overlap_pct": skill_overlap_pct,
    }


def get_missing_skills_suggestions(found_skills: List[str], job_role: str = "Software Developer") -> List[str]:
    """Legacy helper kept for backward compatibility."""
    found_lower = {canonicalize_skill(s) for s in found_skills}
    essential_skills = {
        "Software Developer": ["git", "sql", "python", "javascript", "docker", "agile"],
        "Data Scientist": ["python", "sql", "pandas", "numpy", "machine learning", "tableau"],
        "DevOps Engineer": ["docker", "kubernetes", "aws", "terraform", "jenkins", "linux"],
        "Full Stack Developer": ["react", "node.js", "sql", "git", "docker", "rest api"],
    }
    target_skills = essential_skills.get(job_role, essential_skills["Software Developer"])
    return [format_skill_name(skill) for skill in target_skills if skill not in found_lower]
