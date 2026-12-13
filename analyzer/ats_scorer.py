"""
Weighted Hybrid ATS Scoring Engine
===================================
Evaluates a Resume specifically against a target Job Description (JD)
using a transparent Weighted Hybrid Formula (Total = 100 points):

  1. 70% — Job Description (JD) Alignment Score (70 pts max)
       - Keyword & Skill Overlap:      45 pts (45%)
       - Role & Responsibility Match:  25 pts (25%)
  2. 30% — Resume Formatting & Section Completeness (30 pts max)
       - Essential Sections:           12 pts
       - Measurable Impact Metrics:     7 pts
       - Bullet Point Structure:        5 pts
       - Optimal Length & Contact Info: 6 pts
"""

import math
import re
from collections import Counter
from typing import Dict, List, Optional

from .skill_analyzer import (
    STOPWORDS,
    compare_resume_and_jd_skills,
    detect_resume_sections,
)


ROLE_ACTION_VERBS = {
    "architected", "automated", "built", "collaborated", "created", "delivered",
    "deployed", "designed", "developed", "engineered", "executed", "implemented",
    "improved", "increased", "integrated", "launched", "led", "maintained",
    "managed", "mentored", "migrated", "optimized", "orchestrated", "owned",
    "reduced", "refactored", "scaled", "shipped", "spearheaded", "tested",
}


def _tokenize_for_similarity(text: str) -> List[str]:
    """Tokenize text into meaningful lowercase terms for TF-IDF similarity."""
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", (text or "").lower())
    return [t.strip(".-") for t in tokens if len(t) > 2 and t not in STOPWORDS]


def _compute_tfidf_cosine(text_a: str, text_b: str) -> float:
    """Compute smoothed TF-IDF cosine similarity (0.0 to 1.0) between two texts."""
    tokens_a = _tokenize_for_similarity(text_a)
    tokens_b = _tokenize_for_similarity(text_b)
    if not tokens_a or not tokens_b:
        return 0.0

    docs = [tokens_a, tokens_b]
    n_docs = len(docs)
    df: Counter = Counter()
    for doc in docs:
        df.update(set(doc))

    idf = {term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()}

    def _vec(tokens: List[str]) -> Dict[str, float]:
        counts = Counter(tokens)
        total = len(tokens)
        return {t: (c / total) * idf[t] for t, c in counts.items()}

    va = _vec(tokens_a)
    vb = _vec(tokens_b)

    common = set(va.keys()) & set(vb.keys())
    dot = sum(va[t] * vb[t] for t in common)
    mag_a = math.sqrt(sum(v * v for v in va.values()))
    mag_b = math.sqrt(sum(v * v for v in vb.values()))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


def score_keyword_and_skill_overlap(comparison: Dict) -> Dict:
    """
    45% of Total ATS Score (45 points max).
    Combines JD cataloged skill overlap (weighted 70%) and JD domain keyword
    overlap (weighted 30%). Falls back to domain keywords if JD lists few skills.
    """
    matched_skills = comparison.get("matched_skills", [])
    missing_skills = comparison.get("missing_skills", [])
    total_jd_skills = len(matched_skills) + len(missing_skills)

    matched_kw = comparison.get("matched_keywords", [])
    missing_kw = comparison.get("missing_keywords", [])
    total_jd_kw = len(matched_kw) + len(missing_kw)

    skill_ratio = (len(matched_skills) / total_jd_skills) if total_jd_skills > 0 else None
    kw_ratio = (len(matched_kw) / total_jd_kw) if total_jd_kw > 0 else 0.0

    if skill_ratio is not None and total_jd_kw > 0:
        combined_ratio = (0.70 * skill_ratio) + (0.30 * kw_ratio)
    elif skill_ratio is not None:
        combined_ratio = skill_ratio
    else:
        combined_ratio = kw_ratio

    overlap_pct = round(combined_ratio * 100, 1)
    score = round(min(max(combined_ratio * 45.0, 0.0), 45.0), 1)

    return {
        "score": score,
        "max": 45,
        "overlap_pct": overlap_pct,
        "matched_skills_count": len(matched_skills),
        "total_jd_skills": total_jd_skills,
        "matched_keywords_count": len(matched_kw),
        "total_jd_keywords": total_jd_kw,
        "feedback": (
            f"Matched {len(matched_skills)}/{total_jd_skills} JD skills and "
            f"{len(matched_kw)}/{total_jd_kw} domain keywords ({overlap_pct}% overlap)."
        ),
    }


def score_role_and_responsibility_match(
    resume_text: str, job_description: str, comparison: Dict
) -> Dict:
    """
    25% of Total ATS Score (25 points max).
    Evaluates:
      - Semantic/lexical alignment via smoothed TF-IDF cosine similarity (13 pts)
      - Target role title & domain token match (6 pts)
      - Action verb & responsibility alignment (6 pts)
    """
    # 1. TF-IDF cosine similarity (typical strong resume-JD overlap sits around 0.25-0.65)
    cosine_sim = _compute_tfidf_cosine(resume_text, job_description)
    # Scale smoothly so >= 0.55 cosine gets full 13 points
    sim_ratio = min(cosine_sim / 0.55, 1.0)
    similarity_pts = round(sim_ratio * 13.0, 1)

    # 2. Role title / opening JD tokens match (6 pts)
    role_tokens = comparison.get("jd_requirements", {}).get("role_tokens", [])
    resume_lower = (resume_text or "").lower()
    if role_tokens:
        matched_role_tokens = [
            tok for tok in role_tokens
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", resume_lower)
        ]
        role_ratio = len(matched_role_tokens) / len(role_tokens)
    else:
        matched_role_tokens = []
        role_ratio = 0.5
    role_pts = round(min(role_ratio / 0.65, 1.0) * 6.0, 1)

    # 3. Action verbs & responsibility alignment (6 pts)
    jd_lower = (job_description or "").lower()
    jd_verbs = {v for v in ROLE_ACTION_VERBS if re.search(rf"\b{v}\b", jd_lower)}
    resume_verbs = {v for v in ROLE_ACTION_VERBS if re.search(rf"\b{v}\b", resume_lower)}
    if jd_verbs:
        verb_overlap = len(jd_verbs & resume_verbs) / len(jd_verbs)
        verb_pts = round(min(verb_overlap / 0.70, 1.0) * 6.0, 1)
    else:
        # Fallback to overall action-verb richness on resume
        verb_pts = round(min(len(resume_verbs) / 6.0, 1.0) * 6.0, 1)

    total_role_score = round(min(similarity_pts + role_pts + verb_pts, 25.0), 1)

    return {
        "score": total_role_score,
        "max": 25,
        "cosine_similarity": round(cosine_sim * 100, 1),
        "similarity_points": similarity_pts,
        "role_title_points": role_pts,
        "action_verb_points": verb_pts,
        "matched_role_terms": matched_role_tokens[:8],
        "resume_action_verbs_count": len(resume_verbs),
        "feedback": (
            f"TF-IDF role alignment {round(cosine_sim * 100, 1)}% · "
            f"{len(resume_verbs)} impact action verbs detected."
        ),
    }


def score_formatting_and_completeness(
    resume_text: str, sections_present: Optional[Dict[str, bool]] = None
) -> Dict:
    """
    30% of Total ATS Score (30 points max).
    Audits:
      - Essential Resume Sections (12 pts): Contact (2.5), Experience/Projects (3.5),
        Skills (2.5), Education (2.5), Summary (1.0)
      - Measurable Metrics & Numbers (7 pts)
      - Bullet Point Structure (5 pts)
      - Optimal Length & Contact Details (6 pts)
    """
    if sections_present is None:
        sections_present = detect_resume_sections(resume_text)

    # 1. Essential Sections (12 pts max)
    has_exp_or_proj = sections_present.get("experience_work") or sections_present.get("projects")
    section_score = 0.0
    section_score += 2.5 if sections_present.get("contact_info") else 0.0
    section_score += 3.5 if has_exp_or_proj else 0.0
    section_score += 2.5 if sections_present.get("skills_section") else 0.0
    section_score += 2.5 if sections_present.get("education") else 0.0
    section_score += 1.0 if sections_present.get("summary_objective") else 0.0
    section_score = round(min(section_score, 12.0), 1)

    # 2. Measurable Metrics / Quantified Achievements (7 pts max)
    metric_matches = re.findall(
        r"(\d+(?:\.\d+)?\s*%|\$\s*\d[\d,]*(?:\.\d+)?[kKmMbB]?|\b\d+(?:\.\d+)?\s*(?:x|ms|sec|hours|days|users|customers|clients|requests|million|billion|k\+?)\b)",
        resume_text or "",
        re.I,
    )
    metric_count = len(metric_matches)
    if metric_count >= 5:
        metrics_score = 7.0
    elif metric_count >= 3:
        metrics_score = 5.5
    elif metric_count >= 1:
        metrics_score = 3.5
    else:
        metrics_score = 0.0

    # 3. Bullet Point Structure (5 pts max)
    lines = [ln.strip() for ln in (resume_text or "").splitlines() if ln.strip()]
    bullet_lines = [
        ln for ln in lines if re.match(r"^[-*•●▪◦]\s+\S+", ln)
    ]
    bullet_count = len(bullet_lines)
    if bullet_count >= 8:
        bullet_score = 5.0
    elif bullet_count >= 4:
        bullet_score = 3.5
    elif bullet_count >= 1:
        bullet_score = 2.0
    else:
        bullet_score = 0.5  # minimal baseline if paragraph-only

    # 4. Optimal Length & Contact Completeness (6 pts max)
    word_count = len((resume_text or "").split())
    if 300 <= word_count <= 900:
        length_pts = 3.0
        length_status = f"Optimal ({word_count} words)"
    elif 180 <= word_count < 300 or 900 < word_count <= 1250:
        length_pts = 2.0
        length_status = f"Acceptable ({word_count} words)"
    else:
        length_pts = 1.0
        length_status = f"{'Too brief' if word_count < 180 else 'Too lengthy'} ({word_count} words)"

    has_email = bool(re.search(r"\b[\w._%+-]+@[\w.-]+\.[a-z]{2,}\b", resume_text or "", re.I))
    has_phone = bool(re.search(r"(\+?\d[\d\s\-().]{7,}\d)", resume_text or ""))
    has_profile = bool(re.search(r"(linkedin\.com|github\.com|gitlab\.com)", resume_text or "", re.I))
    contact_pts = (1.0 if has_email else 0.0) + (1.0 if has_phone else 0.0) + (1.0 if has_profile else 0.0)

    length_and_contact_score = round(length_pts + contact_pts, 1)
    total_formatting = round(
        min(section_score + metrics_score + bullet_score + length_and_contact_score, 30.0), 1
    )

    checklist = [
        {"label": "Contact Info (Email / Phone / Profile)", "passed": has_email and (has_phone or has_profile), "detail": "Email & phone/profile verified" if has_email else "Missing email or profile URL"},
        {"label": "Professional Summary / Objective", "passed": bool(sections_present.get("summary_objective")), "detail": "Present" if sections_present.get("summary_objective") else "Missing dedicated summary"},
        {"label": "Experience / Projects Section", "passed": bool(has_exp_or_proj), "detail": "Present" if has_exp_or_proj else "Missing experience or projects header"},
        {"label": "Dedicated Skills Section", "passed": bool(sections_present.get("skills_section")), "detail": "Present" if sections_present.get("skills_section") else "Add a clear Skills header"},
        {"label": "Education Section", "passed": bool(sections_present.get("education")), "detail": "Present" if sections_present.get("education") else "Missing education header"},
        {"label": "Quantified Impact Metrics", "passed": metric_count >= 2, "detail": f"{metric_count} measurable metrics detected" if metric_count else "Add %, $, or scale numbers"},
        {"label": "Structured Bullet Points", "passed": bullet_count >= 4, "detail": f"{bullet_count} bullet points detected" if bullet_count else "Use concise bullet points"},
        {"label": "Optimal Resume Length (300–900 words)", "passed": 300 <= word_count <= 900, "detail": length_status},
    ]

    passed_count = sum(1 for item in checklist if item["passed"])

    return {
        "score": total_formatting,
        "max": 30,
        "section_score": section_score,
        "metrics_score": metrics_score,
        "bullet_score": bullet_score,
        "length_and_contact_score": length_and_contact_score,
        "word_count": word_count,
        "metric_count": metric_count,
        "bullet_count": bullet_count,
        "checklist": checklist,
        "passed_checks": passed_count,
        "total_checks": len(checklist),
        "feedback": (
            f"Passed {passed_count}/{len(checklist)} formatting & completeness checks "
            f"({word_count} words, {metric_count} quantified metrics)."
        ),
    }


def calculate_ats_score(
    resume_text: str,
    job_description: str = "",
    skills_comparison: Optional[Dict] = None,
    sections_data: Optional[Dict[str, bool]] = None,
) -> Dict:
    """
    Main Weighted Hybrid ATS Scoring entrypoint.
    Total Score = JD Alignment (70%) + Formatting & Completeness (30%).
    """
    if skills_comparison is None:
        skills_comparison = compare_resume_and_jd_skills(resume_text, job_description)
    if sections_data is None:
        sections_data = detect_resume_sections(resume_text)

    keyword_overlap = score_keyword_and_skill_overlap(skills_comparison)
    role_match = score_role_and_responsibility_match(
        resume_text, job_description, skills_comparison
    )
    formatting = score_formatting_and_completeness(resume_text, sections_data)

    jd_match_score = round(min(keyword_overlap["score"] + role_match["score"], 70.0), 1)
    formatting_score = formatting["score"]
    total_score = round(min(jd_match_score + formatting_score, 100.0), 1)

    if total_score >= 85:
        grade, grade_label = "A", "Excellent Match"
        overall_feedback = "Strong alignment with the target job description and clean ATS formatting."
    elif total_score >= 70:
        grade, grade_label = "B", "Good Match"
        overall_feedback = "Solid baseline alignment; addressing the top missing JD keywords will boost ranking."
    elif total_score >= 55:
        grade, grade_label = "C", "Moderate Match"
        overall_feedback = "Partial JD alignment; tailor your summary, bullets, and missing technical skills."
    elif total_score >= 40:
        grade, grade_label = "D", "Needs Tailoring"
        overall_feedback = "Significant keyword or formatting gaps relative to this Job Description."
    else:
        grade, grade_label = "F", "Low Match"
        overall_feedback = "Resume requires substantial tailoring to align with this Job Description."

    return {
        "total_score": total_score,
        "max_score": 100,
        "grade": grade,
        "grade_label": grade_label,
        "overall_feedback": overall_feedback,
        "jd_match_score": jd_match_score,
        "jd_match_max": 70,
        "keyword_overlap_score": keyword_overlap["score"],
        "keyword_overlap_max": 45,
        "role_match_score": role_match["score"],
        "role_match_max": 25,
        "formatting_score": formatting_score,
        "formatting_max": 30,
        "matched_skills": skills_comparison.get("matched_skills", []),
        "missing_skills": skills_comparison.get("missing_skills", []),
        "missing_skills_detailed": skills_comparison.get("missing_skills_detailed", []),
        "matched_keywords": skills_comparison.get("matched_keywords", []),
        "missing_keywords": skills_comparison.get("missing_keywords", []),
        "breakdown": {
            "keyword_overlap": keyword_overlap,
            "role_match": role_match,
            "formatting": formatting,
        },
    }
