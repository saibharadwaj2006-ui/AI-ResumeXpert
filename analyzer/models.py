import json
from django.db import models
from django.utils import timezone


class Resume(models.Model):
    """
    Model to store uploaded resume information, target job description,
    hybrid ATS scores, skill gap analysis, and AI coaching upgrades.
    """
    # File storage
    file = models.FileField(upload_to='resumes/')
    filename = models.CharField(max_length=255)
    uploaded_at = models.DateTimeField(default=timezone.now)

    # Mandatory Target Job Description
    job_description = models.TextField(blank=True, default='')

    # Extracted content
    extracted_text = models.TextField(blank=True)

    # Analysis results (stored as JSON strings / numeric scores)
    skills_found = models.TextField(blank=True, default='[]')   # JSON list
    ats_score = models.FloatField(default=0.0)                   # Overall 0-100
    jd_match_score = models.FloatField(default=0.0)              # Out of 70
    keyword_overlap_score = models.FloatField(default=0.0)       # Out of 45
    role_match_score = models.FloatField(default=0.0)            # Out of 25
    formatting_score = models.FloatField(default=0.0)            # Out of 30
    ats_breakdown = models.TextField(blank=True, default='{}')   # JSON dict
    skill_gaps = models.TextField(blank=True, default='{}')      # JSON dict

    # AI-generated content
    ai_suggestions = models.TextField(blank=True)
    resume_upgrades = models.TextField(blank=True, default='{}') # JSON dict
    interview_questions = models.TextField(blank=True, default='{}')

    # Processing status
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    error_message = models.TextField(blank=True)

    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = 'Resume'
        verbose_name_plural = 'Resumes'

    def __str__(self):
        return f"{self.filename} - {self.uploaded_at.strftime('%Y-%m-%d %H:%M')}"

    def _parse_json_field(self, raw_value, default):
        if not raw_value:
            return default
        try:
            return json.loads(raw_value)
        except (json.JSONDecodeError, TypeError):
            return default

    def get_skills_list(self):
        """Parse JSON skills field into Python list."""
        return self._parse_json_field(self.skills_found, [])

    def get_ats_breakdown(self):
        """Parse JSON ATS breakdown into Python dict."""
        return self._parse_json_field(self.ats_breakdown, {})

    def get_skill_gaps(self):
        """Parse JSON skill gaps into Python dict."""
        return self._parse_json_field(self.skill_gaps, {})

    def get_resume_upgrades(self):
        """Parse JSON AI resume upgrades & bullet rewrites into Python dict."""
        return self._parse_json_field(self.resume_upgrades, {})

    def get_interview_questions(self):
        """Parse JSON interview questions into Python dict."""
        return self._parse_json_field(self.interview_questions, {})
