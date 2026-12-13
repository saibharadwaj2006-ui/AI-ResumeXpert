import io
import json
from unittest.mock import patch
import docx
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .ats_scorer import calculate_ats_score
from .models import Resume
from .pdf_extractor import INVALID_RESUME_MESSAGE, extract_resume_text, validate_is_resume
from .rag_pipeline import DualContextRAGPipeline
from .skill_analyzer import compare_resume_and_jd_skills


SAMPLE_RESUME_TEXT = """
Jane Doe
jane.doe@example.com | +1-555-234-5678 | linkedin.com/in/janedoe | github.com/janedoe

Professional Summary
Backend Software Engineer with 4+ years of experience building scalable REST APIs and microservices in Python, Django, FastAPI, PostgreSQL, and Docker.

Technical Skills
Python, Django, FastAPI, PostgreSQL, Redis, Docker, Git, AWS, REST API, CI/CD, Pytest

Work Experience
Senior Backend Engineer | CloudScale Inc. | 2022 - Present
- Architected Python and Django REST APIs serving 1.5M daily requests, reducing p95 latency by 35%.
- Containerized microservices with Docker and automated CI/CD pipelines via GitHub Actions.
- Optimized PostgreSQL queries and Redis caching, cutting database CPU load by 40%.

Projects
AI Document Search Platform
- Built a RAG search service using Python, FastAPI, and TF-IDF retrieval across 50,000+ documents.

Education
B.Tech in Computer Science, State University, 2020
"""

SAMPLE_JD = """
Senior Python Backend Engineer
We are looking for a Backend Engineer skilled in Python, Django, PostgreSQL, Docker, Kubernetes, AWS, and REST APIs.
Required Responsibilities:
- Design and build scalable backend services and microservices in Python and Django.
- Optimize PostgreSQL database performance and deploy containerized workloads on AWS and Kubernetes.
- Collaborate cross-functionally and maintain automated CI/CD and unit testing pipelines.
"""


def _make_docx_bytes(text: str) -> bytes:
    document = docx.Document()
    for line in text.strip().splitlines():
        if line.strip():
            document.add_paragraph(line.strip())
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


class ResumeUpgradeV2Tests(TestCase):
    def test_validate_is_resume_accepts_valid_resume(self):
        ok, _ = validate_is_resume(SAMPLE_RESUME_TEXT)
        self.assertTrue(ok)

    def test_validate_is_resume_rejects_non_resume_text(self):
        ok_short, msg_short = validate_is_resume("Hello world this is a short invoice.")
        self.assertFalse(ok_short)
        self.assertEqual(msg_short, INVALID_RESUME_MESSAGE)

        # >80 words prose with no contact info or resume headers
        essay = " ".join(["technology"] * 95)
        ok_essay, msg_essay = validate_is_resume(essay)
        self.assertFalse(ok_essay)
        self.assertEqual(msg_essay, INVALID_RESUME_MESSAGE)

    def test_docx_extraction_paragraphs_and_tables(self):
        document = docx.Document()
        document.add_paragraph("Jane Doe | jane@example.com")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Skills"
        table.cell(0, 1).text = "Python, Django, Docker"
        buf = io.BytesIO()
        document.save(buf)
        buf.seek(0)

        res = extract_resume_text(buf, filename="sample.docx")
        self.assertTrue(res["success"])
        self.assertEqual(res["method"], "python-docx")
        self.assertIn("Jane Doe", res["text"])
        self.assertIn("Python, Django, Docker", res["text"])

    def test_hybrid_ats_scoring_weights(self):
        comp = compare_resume_and_jd_skills(SAMPLE_RESUME_TEXT, SAMPLE_JD)
        ats = calculate_ats_score(SAMPLE_RESUME_TEXT, SAMPLE_JD, skills_comparison=comp)

        self.assertEqual(ats["jd_match_max"], 70)
        self.assertEqual(ats["keyword_overlap_max"], 45)
        self.assertEqual(ats["role_match_max"], 25)
        self.assertEqual(ats["formatting_max"], 30)
        self.assertGreater(ats["total_score"], 60)
        self.assertIn("Kubernetes", ats["missing_skills"])
        self.assertIn("Python", ats["matched_skills"])

    def test_dual_rag_indexes_both_sources(self):
        rag = DualContextRAGPipeline(SAMPLE_RESUME_TEXT, SAMPLE_JD)
        info = rag.get_pipeline_info()
        self.assertGreater(info["resume_chunks"], 0)
        self.assertGreater(info["jd_chunks"], 0)

        dual = rag.get_dual_context("Kubernetes AWS Docker")
        self.assertTrue(all(c["source"] == "resume" for c in dual["resume_chunks"]))
        self.assertTrue(all(c["source"] == "job_description" for c in dual["jd_chunks"]))

    def test_home_post_enforces_jd_and_valid_resume(self):
        docx_bytes = _make_docx_bytes(SAMPLE_RESUME_TEXT)
        upload = SimpleUploadedFile(
            "jane_resume.docx",
            docx_bytes,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        # Missing JD should return 400 and not save Resume
        resp_no_jd = self.client.post(reverse("home"), {"resume_file": upload, "job_description": ""})
        self.assertEqual(resp_no_jd.status_code, 400)
        self.assertEqual(Resume.objects.count(), 0)

        # Invalid extension should return 400
        bad_file = SimpleUploadedFile("notes.txt", b"just some text", content_type="text/plain")
        resp_bad_ext = self.client.post(
            reverse("home"), {"resume_file": bad_file, "job_description": SAMPLE_JD}
        )
        self.assertEqual(resp_bad_ext.status_code, 400)
        self.assertEqual(Resume.objects.count(), 0)

        # Non-resume DOCX should return 400 with exact invalid resume message
        non_resume_bytes = _make_docx_bytes("Recipe for chocolate cake. Mix flour sugar eggs and bake.")
        non_resume_file = SimpleUploadedFile("recipe.docx", non_resume_bytes)
        resp_non_resume = self.client.post(
            reverse("home"), {"resume_file": non_resume_file, "job_description": SAMPLE_JD}
        )
        self.assertEqual(resp_non_resume.status_code, 400)
        self.assertContains(resp_non_resume, INVALID_RESUME_MESSAGE, status_code=400)
        self.assertEqual(Resume.objects.count(), 0)

    @patch("analyzer.ai_generator.call_gemini", return_value=None)
    def test_end_to_end_docx_upload_results_history_and_rag_api(self, _mock_gemini):
        docx_bytes = _make_docx_bytes(SAMPLE_RESUME_TEXT)
        upload = SimpleUploadedFile(
            "jane_doe_resume.docx",
            docx_bytes,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        resp = self.client.post(
            reverse("home"),
            {"resume_file": upload, "job_description": SAMPLE_JD},
        )
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(Resume.objects.count(), 1)
        resume = Resume.objects.first()

        try:
            results_resp = self.client.get(reverse("results", kwargs={"pk": resume.pk}))
            self.assertEqual(results_resp.status_code, 200)
            self.assertContains(results_resp, "ATS Score Breakdown")
            self.assertContains(results_resp, "AI Bullet Rewrites")

            history_resp = self.client.get(reverse("history"))
            self.assertEqual(history_resp.status_code, 200)
            self.assertContains(history_resp, "jane_doe_resume.docx")

            rag_resp = self.client.post(
                reverse("api_rag_query", kwargs={"pk": resume.pk}),
                data=json.dumps({"query": "Docker Kubernetes"}),
                content_type="application/json",
            )
            self.assertEqual(rag_resp.status_code, 200)
            payload = rag_resp.json()
            self.assertIn("[RESUME CONTEXT]", payload["context"])
            self.assertIn("[JOB DESCRIPTION CONTEXT]", payload["context"])
        finally:
            # Clean up uploaded test file from media/resumes
            if resume.file:
                resume.file.delete(save=False)
