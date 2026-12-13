"""
Django Views for AI-ResumeXpert (v2.0)
======================================
Handles multi-format (.pdf / .docx) resume ingestion, strict rule-based
resume verification, mandatory Job Description alignment, hybrid ATS scoring,
Dual-Source RAG + Gemini coaching, and history management.
"""

import json
import os
from django.contrib import messages
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render

from .ai_generator import generate_jd_tailored_coaching
from .ats_scorer import calculate_ats_score
from .models import Resume
from .pdf_extractor import (
    ALLOWED_EXTENSIONS,
    INVALID_RESUME_MESSAGE,
    extract_resume_text,
    validate_is_resume,
)
from .rag_pipeline import DualContextRAGPipeline
from .skill_analyzer import compare_resume_and_jd_skills, detect_resume_sections


def _render_home_with_error(request, error_text: str, job_description: str = ""):
    """Render home.html with a prominent inline validation error and preserved JD text."""
    recent_resumes = Resume.objects.filter(status="completed").order_by("-uploaded_at")[:5]
    return render(
        request,
        "analyzer/home.html",
        {
            "recent_resumes": recent_resumes,
            "error_banner": error_text,
            "job_description_value": job_description,
        },
        status=400,
    )


def _cleanup_temp_upload(uploaded_file):
    """Ensure any temporary file on disk from Django upload handling is removed on failure."""
    try:
        if hasattr(uploaded_file, "temporary_file_path"):
            temp_path = uploaded_file.temporary_file_path()
            if temp_path and os.path.exists(temp_path):
                uploaded_file.close()
                if os.path.exists(temp_path):
                    os.remove(temp_path)
    except Exception:
        pass


def home(request):
    """
    Home page:
      GET  -> Show upload form (.pdf/.docx) + mandatory JD input + recent analyses
      POST -> Validate format, JD, and resume authenticity -> score & coach -> results
    """
    if request.method == "POST":
        job_description = request.POST.get("job_description", "").strip()
        uploaded_file = request.FILES.get("resume_file")

        # ── Step 1: Validate uploaded file presence, extension & size ──────
        if not uploaded_file:
            return _render_home_with_error(
                request,
                "Please select a resume file (.pdf or .docx) to upload.",
                job_description,
            )

        ext = os.path.splitext(uploaded_file.name.lower())[1]
        if ext not in ALLOWED_EXTENSIONS:
            _cleanup_temp_upload(uploaded_file)
            return _render_home_with_error(
                request,
                "Unsupported file format. Only PDF (.pdf) and Microsoft Word (.docx) files are accepted.",
                job_description,
            )

        if uploaded_file.size > 10 * 1024 * 1024:
            _cleanup_temp_upload(uploaded_file)
            return _render_home_with_error(
                request,
                "File is too large. Maximum allowed file size is 10MB.",
                job_description,
            )

        # ── Step 2: Enforce mandatory Job Description ──────────────────────
        if not job_description:
            _cleanup_temp_upload(uploaded_file)
            return _render_home_with_error(
                request,
                "Target Job Description is required. Please paste the job description before analyzing.",
                job_description,
            )

        if len(job_description) < 30:
            _cleanup_temp_upload(uploaded_file)
            return _render_home_with_error(
                request,
                "Job Description is too short (minimum 30 characters required for accurate matching).",
                job_description,
            )

        # ── Step 3: Extract text & verify document is actually a resume ────
        extraction_result = extract_resume_text(uploaded_file, filename=uploaded_file.name)
        if not extraction_result.get("success"):
            _cleanup_temp_upload(uploaded_file)
            return _render_home_with_error(
                request,
                INVALID_RESUME_MESSAGE,
                job_description,
            )

        resume_text = extraction_result["text"]
        is_valid, _validation_msg = validate_is_resume(resume_text)
        if not is_valid:
            _cleanup_temp_upload(uploaded_file)
            return _render_home_with_error(
                request,
                INVALID_RESUME_MESSAGE,
                job_description,
            )

        # Reset file pointer after extraction before saving to media storage
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        # ── Step 4: Persist record and run Hybrid ATS + Dual-RAG Pipeline ──
        resume = Resume.objects.create(
            file=uploaded_file,
            filename=uploaded_file.name,
            job_description=job_description,
            extracted_text=resume_text,
            status="processing",
        )

        try:
            skills_comparison = compare_resume_and_jd_skills(resume_text, job_description)
            sections_data = detect_resume_sections(resume_text)
            resume.skills_found = json.dumps(
                skills_comparison["resume_skills_data"]["all_skills"]
            )

            ats_result = calculate_ats_score(
                resume_text=resume_text,
                job_description=job_description,
                skills_comparison=skills_comparison,
                sections_data=sections_data,
            )

            resume.ats_score = ats_result["total_score"]
            resume.jd_match_score = ats_result["jd_match_score"]
            resume.keyword_overlap_score = ats_result["keyword_overlap_score"]
            resume.role_match_score = ats_result["role_match_score"]
            resume.formatting_score = ats_result["formatting_score"]
            resume.ats_breakdown = json.dumps(ats_result)

            skill_gaps_payload = {
                "matched_skills": ats_result["matched_skills"],
                "missing_skills": ats_result["missing_skills"],
                "missing_skills_detailed": ats_result["missing_skills_detailed"],
                "matched_keywords": ats_result["matched_keywords"],
                "missing_keywords": ats_result["missing_keywords"],
                "skill_overlap_pct": skills_comparison["skill_overlap_pct"],
                "extra_resume_skills": skills_comparison["extra_resume_skills"],
            }
            resume.skill_gaps = json.dumps(skill_gaps_payload)

            rag = DualContextRAGPipeline(resume_text, job_description)
            coaching = generate_jd_tailored_coaching(
                resume_text=resume_text,
                job_description=job_description,
                ats_result=ats_result,
                skill_comparison=skills_comparison,
                rag_pipeline=rag,
            )

            resume.resume_upgrades = json.dumps(coaching)
            resume.ai_suggestions = coaching.get("markdown_summary", "")
            resume.status = "completed"
            resume.save()

            return redirect("results", pk=resume.pk)

        except Exception as exc:
            if resume.file and os.path.exists(resume.file.path):
                try:
                    os.remove(resume.file.path)
                except OSError:
                    pass
            resume.status = "failed"
            resume.error_message = str(exc)
            resume.save()
            return _render_home_with_error(
                request,
                f"Analysis failed unexpectedly: {exc}",
                job_description,
            )

    recent_resumes = Resume.objects.filter(status="completed").order_by("-uploaded_at")[:5]
    return render(request, "analyzer/home.html", {"recent_resumes": recent_resumes})


def results(request, pk):
    """Display ordered, tabbed v2.0 analysis report for a resume vs. target JD."""
    resume = get_object_or_404(Resume, pk=pk)

    skills_list = resume.get_skills_list()
    ats_data = resume.get_ats_breakdown()
    skill_gaps = resume.get_skill_gaps()
    upgrades = resume.get_resume_upgrades()

    # Graceful compatibility with pre-v2 database entries
    jd_match_score = resume.jd_match_score or ats_data.get("jd_match_score", 0.0)
    formatting_score = resume.formatting_score or ats_data.get("formatting_score", 0.0)
    keyword_overlap_score = resume.keyword_overlap_score or ats_data.get("keyword_overlap_score", 0.0)
    role_match_score = resume.role_match_score or ats_data.get("role_match_score", 0.0)

    matched_skills = skill_gaps.get("matched_skills", ats_data.get("matched_skills", []))
    missing_skills_detailed = skill_gaps.get(
        "missing_skills_detailed", ats_data.get("missing_skills_detailed", [])
    )
    missing_skills = skill_gaps.get("missing_skills", ats_data.get("missing_skills", []))

    verdict = upgrades.get("role_fit_verdict", {})
    critical_skill_gaps = upgrades.get("critical_skill_gaps", [])
    targeted_upgrades = upgrades.get("targeted_upgrades", [])
    bullet_rewrites = upgrades.get("bullet_rewrites", [])
    ai_generated = upgrades.get("ai_generated", False)

    # Calculate percentages for visual progress bars
    jd_pct = round((jd_match_score / 70.0) * 100, 1) if jd_match_score else 0
    fmt_pct = round((formatting_score / 30.0) * 100, 1) if formatting_score else 0
    kw_pct = round((keyword_overlap_score / 45.0) * 100, 1) if keyword_overlap_score else 0
    role_pct = round((role_match_score / 25.0) * 100, 1) if role_match_score else 0

    file_ext = os.path.splitext(resume.filename.lower())[1].lstrip(".").upper() or "FILE"

    context = {
        "resume": resume,
        "file_ext": file_ext,
        "skills_list": skills_list,
        "ats_data": ats_data,
        "ats_score": resume.ats_score,
        "ats_grade": ats_data.get("grade", "N/A"),
        "ats_label": ats_data.get("grade_label", "Analysis Report"),
        "overall_feedback": ats_data.get("overall_feedback", ""),
        "jd_match_score": jd_match_score,
        "formatting_score": formatting_score,
        "keyword_overlap_score": keyword_overlap_score,
        "role_match_score": role_match_score,
        "jd_pct": jd_pct,
        "fmt_pct": fmt_pct,
        "kw_pct": kw_pct,
        "role_pct": role_pct,
        "breakdown": ats_data.get("breakdown", {}),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "missing_skills_detailed": missing_skills_detailed,
        "matched_keywords": skill_gaps.get("matched_keywords", []),
        "missing_keywords": skill_gaps.get("missing_keywords", []),
        "skill_overlap_pct": skill_gaps.get("skill_overlap_pct", 0),
        "verdict": verdict,
        "critical_skill_gaps": critical_skill_gaps,
        "targeted_upgrades": targeted_upgrades,
        "bullet_rewrites": bullet_rewrites,
        "ai_generated": ai_generated,
        "ai_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
    }

    return render(request, "analyzer/results.html", context)


def history(request):
    """Show all previously analyzed resumes in a clean Google Material table."""
    resumes = Resume.objects.all().order_by("-uploaded_at")
    return render(request, "analyzer/history.html", {"resumes": resumes})


def delete_resume(request, pk):
    """Delete a resume analysis and remove its uploaded file."""
    resume = get_object_or_404(Resume, pk=pk)
    if request.method == "POST":
        if resume.file:
            try:
                if os.path.exists(resume.file.path):
                    os.remove(resume.file.path)
            except Exception:
                pass
        resume.delete()
        messages.success(request, "Resume report deleted successfully.")
    return redirect("history")


def api_rag_query(request, pk):
    """Query the Dual-Source RAG pipeline (Resume + JD) for a resume."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    resume = get_object_or_404(Resume, pk=pk)

    try:
        data = json.loads(request.body)
        query = data.get("query", "").strip()

        if not query:
            return JsonResponse({"error": "Query required"}, status=400)

        if not resume.extracted_text:
            return JsonResponse({"error": "No text extracted from resume"}, status=400)

        rag = DualContextRAGPipeline(resume.extracted_text, resume.job_description)
        context = rag.get_context_for_query(query)
        pipeline_info = rag.get_pipeline_info()

        return JsonResponse({
            "context": context,
            "pipeline_info": pipeline_info,
            "query": query,
        })

    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON"}, status=400)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=500)
