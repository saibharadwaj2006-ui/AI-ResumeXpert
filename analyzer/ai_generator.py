"""
Grounded Gemini AI Coaching & Content Generator
===============================================
Uses the Dual-Source RAG pipeline (Resume + Job Description) to produce
structured, ordered coaching JSON via the Gemini API:
  1. Critical Skill Gaps (JD vs. Resume, ranked by priority)
  2. Targeted Resume Upgrades (section-by-section)
  3. AI Bullet-Point Rewrites (before vs. after, zero fabrication)
  4. Role Fit Verdict (concise readiness assessment)
"""

import json
import os
import re
from typing import Dict, List, Optional


DEFAULT_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
]


def _get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        try:
            from django.conf import settings
            key = getattr(settings, "GEMINI_API_KEY", "").strip()
        except Exception:
            pass
    return key


def get_gemini_models_to_try() -> List[str]:
    custom_model = os.getenv("GEMINI_MODEL", "").strip()
    if custom_model:
        return [custom_model] + [m for m in DEFAULT_GEMINI_MODELS if m != custom_model]
    return list(DEFAULT_GEMINI_MODELS)


def call_gemini(prompt: str, expect_json: bool = False) -> Optional[str]:
    """
    Call Gemini API using the configured GEMINI_API_KEY.
    Tries configured/supported Flash models in order and returns text or None.
    """
    api_key = _get_api_key()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
    except Exception:
        return None

    generation_config = {"temperature": 0.35}
    if expect_json:
        generation_config["response_mime_type"] = "application/json"

    for model_name in get_gemini_models_to_try():
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(
                prompt,
                generation_config=generation_config,
                request_options={"timeout": 25},
            )
            if response and getattr(response, "text", None):
                return response.text.strip()
        except Exception:
            # Try next model or retry without response_mime_type if unsupported
            if expect_json:
                try:
                    model = genai.GenerativeModel(model_name)
                    response = model.generate_content(
                        prompt,
                        request_options={"timeout": 25},
                    )
                    if response and getattr(response, "text", None):
                        return response.text.strip()
                except Exception:
                    continue
            continue

    return None


def _extract_json_object(raw_text: str) -> Optional[Dict]:
    """Safely parse a JSON object from Gemini output (handling optional markdown fences)."""
    if not raw_text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.I | re.M).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def _extract_candidate_bullets(resume_text: str, limit: int = 6) -> List[str]:
    """Extract existing bullet-like experience/project lines from the resume."""
    bullets: List[str] = []
    for raw_line in (resume_text or "").splitlines():
        line = raw_line.strip()
        if re.match(r"^[-*]\s+", line):
            cleaned = re.sub(r"^[-*]\s+", "", line).strip()
            if 25 <= len(cleaned) <= 240:
                bullets.append(cleaned)
        elif 40 <= len(line) <= 200 and re.match(
            r"^(Developed|Built|Designed|Implemented|Led|Created|Managed|Optimized|Engineered|Automated|Reduced|Improved|Deployed|Integrated)\b",
            line,
            re.I,
        ):
            bullets.append(line)

    # Deduplicate preserving order
    seen = set()
    unique = []
    for b in bullets:
        key = b.lower()[:45]
        if key not in seen:
            seen.add(key)
            unique.append(b)
    return unique[:limit]


def generate_jd_tailored_coaching(
    resume_text: str,
    job_description: str,
    ats_result: Dict,
    skill_comparison: Dict,
    rag_pipeline=None,
) -> Dict:
    """
    Generate structured, JD-grounded coaching using Dual-Source RAG context
    and the Gemini API. Falls back gracefully if API key is missing/unavailable.
    """
    if rag_pipeline is not None:
        skills_ctx = rag_pipeline.get_dual_context(
            "required technical skills tools frameworks qualifications", top_k_per_source=3
        )
        exp_ctx = rag_pipeline.get_dual_context(
            "work experience projects responsibilities impact metrics", top_k_per_source=3
        )
        summary_ctx = rag_pipeline.get_dual_context(
            "summary profile education role title", top_k_per_source=2
        )
        resume_context = (
            f"--- Summary & Education ---\n{summary_ctx['resume_context']}\n\n"
            f"--- Experience & Projects ---\n{exp_ctx['resume_context']}\n\n"
            f"--- Skills & Tools ---\n{skills_ctx['resume_context']}"
        )
        jd_context = (
            f"--- Role & Responsibilities ---\n{exp_ctx['jd_context']}\n\n"
            f"--- Required Skills ---\n{skills_ctx['jd_context']}"
        )
    else:
        resume_context = (resume_text or "")[:3000]
        jd_context = (job_description or "")[:2000]

    candidate_bullets = _extract_candidate_bullets(resume_text, limit=6)
    matched_skills = ats_result.get("matched_skills", [])
    missing_skills = ats_result.get("missing_skills", [])
    missing_kw = ats_result.get("missing_keywords", [])[:12]

    prompt = f"""You are an expert ATS Resume Strategist and Technical Career Coach.
Analyze the candidate's resume strictly against the provided Target Job Description using ONLY the facts present in the resume context. NEVER fabricate roles, companies, degrees, or experience the candidate does not have.

[DUAL-RAG RESUME CONTEXT]
{resume_context}

[DUAL-RAG JOB DESCRIPTION CONTEXT]
{jd_context}

[EXISTING RESUME BULLETS]
{json.dumps(candidate_bullets, indent=2)}

[HYBRID ATS METRICS]
- Overall ATS Score: {ats_result.get('total_score', 0)}/100 ({ats_result.get('grade_label', '')})
- JD Alignment Score: {ats_result.get('jd_match_score', 0)}/70 (Keyword Overlap: {ats_result.get('keyword_overlap_score', 0)}/45, Role Match: {ats_result.get('role_match_score', 0)}/25)
- Formatting & Completeness: {ats_result.get('formatting_score', 0)}/30
- Matched JD Skills: {', '.join(matched_skills) if matched_skills else 'None'}
- Missing JD Skills: {', '.join(missing_skills) if missing_skills else 'None'}
- Missing JD Keywords: {', '.join(missing_kw) if missing_kw else 'None'}

Return ONLY a valid JSON object matching this exact schema:
{{
  "role_fit_verdict": {{
    "status": "Strong Fit" | "Moderate Fit" | "Needs Tailoring" | "Gap Identified",
    "summary": "2-3 sentence objective assessment of candidate readiness for this specific JD.",
    "top_strengths": ["strength 1", "strength 2", "strength 3"],
    "top_blockers": ["blocker 1", "blocker 2"]
  }},
  "critical_skill_gaps": [
    {{
      "skill": "Skill or requirement name from JD",
      "priority": "High" | "Medium" | "Low",
      "reason": "Why this matters for the target JD",
      "how_to_address": "Concrete way to demonstrate or close this gap without fabricating experience"
    }}
  ],
  "targeted_upgrades": [
    {{
      "section": "Summary" | "Experience" | "Projects" | "Skills",
      "priority": "High" | "Medium" | "Low",
      "current_issue": "Specific gap observed in this section of the resume",
      "recommendation": "Exact actionable edit tailored to this JD",
      "keywords_to_add": ["keyword1", "keyword2"]
    }}
  ],
  "bullet_rewrites": [
    {{
      "section": "Experience" | "Projects",
      "original_bullet": "Exact or closely paraphrased bullet from the resume",
      "rewritten_bullet": "Stronger STAR/impact-driven bullet integrating relevant JD terminology truthfully",
      "keywords_added": ["keyword1", "keyword2"],
      "improvement_note": "Brief explanation of why the rewrite improves ATS & recruiter impact"
    }}
  ]
}}

Rules:
- Order `critical_skill_gaps` and `targeted_upgrades` from highest priority to lowest.
- Provide 3 to 6 `critical_skill_gaps` (if no major gaps exist, focus on nice-to-have differentiators).
- Provide 4 `targeted_upgrades` covering Summary, Experience, Projects, and Skills.
- Provide 3 to 5 `bullet_rewrites` grounded strictly in existing resume bullets (use placeholders like [X%] only when prompting the candidate to fill in their real metric, never invent fake numbers).
- Return ONLY valid JSON."""

    raw_response = call_gemini(prompt, expect_json=True)
    parsed = _extract_json_object(raw_response) if raw_response else None

    if parsed and all(
        k in parsed for k in ("role_fit_verdict", "critical_skill_gaps", "targeted_upgrades", "bullet_rewrites")
    ):
        parsed["ai_generated"] = True
        parsed["markdown_summary"] = _coaching_to_markdown(parsed)
        return parsed

    fallback = generate_fallback_jd_coaching(
        resume_text=resume_text,
        job_description=job_description,
        ats_result=ats_result,
        skill_comparison=skill_comparison,
    )
    fallback["ai_generated"] = False
    fallback["markdown_summary"] = _coaching_to_markdown(fallback)
    return fallback


def generate_fallback_jd_coaching(
    resume_text: str,
    job_description: str,
    ats_result: Dict,
    skill_comparison: Dict,
) -> Dict:
    """Deterministic, JD-grounded fallback coaching when Gemini API is unavailable."""
    total_score = ats_result.get("total_score", 0)
    matched_skills = ats_result.get("matched_skills", [])
    missing_detailed = skill_comparison.get("missing_skills_detailed", [])
    missing_kw = ats_result.get("missing_keywords", [])[:6]
    bullets = _extract_candidate_bullets(resume_text, limit=4)

    if total_score >= 78:
        verdict_status = "Strong Fit"
        verdict_summary = (
            f"Your resume demonstrates strong alignment ({total_score}/100) with {len(matched_skills)} matched JD skills. "
            "Fine-tuning bullet phrasing with JD-specific terminology will maximize ATS ranking."
        )
    elif total_score >= 60:
        verdict_status = "Moderate Fit"
        verdict_summary = (
            f"Your resume shows solid core overlap ({total_score}/100), but key JD requirements are underrepresented. "
            "Adding missing technical keywords and quantified outcomes to your Experience and Projects will substantially raise your match."
        )
    elif total_score >= 42:
        verdict_status = "Needs Tailoring"
        verdict_summary = (
            f"Current alignment is {total_score}/100. Several priority JD skills and role keywords are missing from your resume text."
        )
    else:
        verdict_status = "Gap Identified"
        verdict_summary = (
            f"Alignment is currently {total_score}/100, indicating major skill or domain gaps between your resume and this target JD."
        )

    strengths = [
        f"Matched {len(matched_skills)} core skills from the Job Description"
        if matched_skills
        else "Resume passes structural and contact-information validation",
        f"Formatting & completeness scored {ats_result.get('formatting_score', 0)}/30",
    ]
    if matched_skills:
        strengths.append(f"Demonstrates relevant background in {', '.join(matched_skills[:5])}")

    blockers = []
    if missing_detailed:
        top_miss = ", ".join(item["skill"] for item in missing_detailed[:4])
        blockers.append(f"Missing priority JD skills: {top_miss}")
    if ats_result.get("breakdown", {}).get("formatting", {}).get("metric_count", 0) < 2:
        blockers.append("Limited quantified impact metrics (%, $, scale numbers) in experience bullets")
    if not blockers:
        blockers.append("Role-specific phrasing could mirror JD responsibilities more closely")

    critical_gaps = []
    for item in missing_detailed[:6]:
        critical_gaps.append({
            "skill": item["skill"],
            "priority": item["priority"],
            "reason": f"Appears in the target JD ({item['category']}) and was not detected in your resume.",
            "how_to_address": (
                f"If you have hands-on exposure to {item['skill']}, list it explicitly in your Skills section "
                f"and reference how you applied it in a project or work bullet."
            ),
        })
    if not critical_gaps and missing_kw:
        for kw in missing_kw[:4]:
            critical_gaps.append({
                "skill": kw.title(),
                "priority": "Medium",
                "reason": "Domain keyword emphasized in the target Job Description.",
                "how_to_address": f"Weave '{kw}' naturally into your summary or project descriptions where accurate.",
            })

    top_gap_names = [g["skill"] for g in critical_gaps[:4]]
    targeted_upgrades = [
        {
            "section": "Summary",
            "priority": "High",
            "current_issue": "Generic or unaligned opening pitch relative to the target JD.",
            "recommendation": "Lead with a 2–3 line summary mirroring the target role title, years of experience, and top overlapping skills.",
            "keywords_to_add": (matched_skills[:3] + top_gap_names[:2])[:4],
        },
        {
            "section": "Skills",
            "priority": "High",
            "current_issue": f"{len(missing_detailed)} JD skills are absent or phrased differently from the posting.",
            "recommendation": "Group skills cleanly (Languages, Frameworks, Cloud/DevOps, Databases) and use exact JD naming conventions for tools you know.",
            "keywords_to_add": top_gap_names[:4],
        },
        {
            "section": "Experience",
            "priority": "High",
            "current_issue": "Experience bullets need stronger JD keyword integration and measurable results.",
            "recommendation": "Start each bullet with a high-impact verb (Architected, Engineered, Optimized) and include concrete metrics (%, latency, users).",
            "keywords_to_add": missing_kw[:3],
        },
        {
            "section": "Projects",
            "priority": "Medium",
            "current_issue": "Project descriptions can better highlight architecture decisions and target stack alignment.",
            "recommendation": "Highlight 2–3 relevant projects specifying the exact tech stack, scale, and measurable outcome.",
            "keywords_to_add": (top_gap_names[:2] + matched_skills[:2])[:3],
        },
    ]

    bullet_rewrites = []
    kw_pool = top_gap_names + [k.title() for k in missing_kw[:3]]
    for idx, orig in enumerate(bullets[:4]):
        suggested_kw = kw_pool[idx % len(kw_pool)] if kw_pool else "production reliability"
        # Clean leading verb or enhance phrasing without inventing fake data
        clean_orig = orig.rstrip(".")
        rewritten = (
            f"{clean_orig}, applying {suggested_kw} best practices to deliver measurable improvements "
            f"(quantify impact: e.g., [X% faster / Y users served])."
        )
        bullet_rewrites.append({
            "section": "Experience / Projects",
            "original_bullet": orig,
            "rewritten_bullet": rewritten,
            "keywords_added": [suggested_kw],
            "improvement_note": f"Integrates JD-relevant focus ({suggested_kw}) and prompts measurable impact framing.",
        })

    if not bullet_rewrites:
        bullet_rewrites.append({
            "section": "Experience",
            "original_bullet": "Worked on backend and frontend application features.",
            "rewritten_bullet": "Engineered full-stack features aligned with target architecture, improving reliability and user workflow efficiency by [X%].",
            "keywords_added": top_gap_names[:2] or ["Architecture"],
            "improvement_note": "Replaces passive phrasing with action verbs, JD terminology, and a placeholder for verified metrics.",
        })

    return {
        "role_fit_verdict": {
            "status": verdict_status,
            "summary": verdict_summary,
            "top_strengths": strengths,
            "top_blockers": blockers,
        },
        "critical_skill_gaps": critical_gaps,
        "targeted_upgrades": targeted_upgrades,
        "bullet_rewrites": bullet_rewrites,
    }


def _coaching_to_markdown(coaching: Dict) -> str:
    """Convert structured coaching JSON to clean Markdown for legacy `ai_suggestions` field."""
    verdict = coaching.get("role_fit_verdict", {})
    lines = [
        f"## Role Fit Verdict: {verdict.get('status', 'N/A')}",
        verdict.get("summary", ""),
        "",
        "### Targeted Resume Upgrades",
    ]
    for up in coaching.get("targeted_upgrades", []):
        lines.append(f"- **{up.get('section', '')} ({up.get('priority', '')}):** {up.get('recommendation', '')}")
    return "\n".join(lines).strip()


# Legacy helper retained for compatibility
def generate_resume_suggestions(resume_text: str, skills: List[str], ats_score: float, rag_pipeline=None) -> str:
    return (
        f"Overall ATS Score: {ats_score}/100. Detected {len(skills)} skills: "
        f"{', '.join(skills[:12]) if skills else 'None'}."
    )


def generate_interview_questions(resume_text: str, skills: List[str], rag_pipeline=None) -> Dict:
    return {}
