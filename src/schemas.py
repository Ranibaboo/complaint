"""
src/schemas.py - Pydantic data schemas for the complaint routing system.
"""

from __future__ import annotations
from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field
import uuid


# ─────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────

class Priority(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class ComplaintStatus(str, Enum):
    PENDING = "Pending"
    ASSIGNED = "Assigned"
    IN_PROGRESS = "In Progress"
    RESOLVED = "Resolved"
    CLOSED = "Closed"


class Department(str, Enum):
    WATER = "Water & Sanitation"
    ELECTRICITY = "Electricity"
    ROADS = "Roads & Infrastructure"
    HEALTH = "Health Services"
    ENVIRONMENT = "Environment"
    TAXATION = "Taxation"
    PUBLIC_SAFETY = "Public Safety"
    EDUCATION = "Education"
    HOUSING = "Housing"
    GENERAL = "General Administration"


class OfficerAvailability(str, Enum):
    AVAILABLE = "Available"
    BUSY = "Busy"
    ON_LEAVE = "On Leave"
    OFFLINE = "Offline"


# ─────────────────────────────────────────────
# Complaint Schema
# ─────────────────────────────────────────────

class Location(BaseModel):
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    district: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None


class MediaInput(BaseModel):
    """Represents attached audio or video file."""
    file_path: str
    media_type: str  # "audio" | "video"
    transcript: Optional[str] = None
    duration_seconds: Optional[float] = None


class Complaint(BaseModel):
    complaint_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    language: Optional[str] = None          # ISO 639-1 code, e.g. "en", "hi", "fr"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    location: Optional[Location] = None
    category: Optional[str] = None           # inferred by model
    media: Optional[MediaInput] = None
    status: ComplaintStatus = ComplaintStatus.PENDING
    priority: Optional[Priority] = None
    assigned_officer_id: Optional[str] = None
    eta_days: Optional[float] = None
    embedding: Optional[List[float]] = None  # stored as list for JSON compat
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ComplaintRecord(Complaint):
    """Complaint with ground-truth labels (for training)."""
    true_priority: Optional[Priority] = None
    true_eta_days: Optional[float] = None
    true_officer_id: Optional[str] = None
    resolution_notes: Optional[str] = None
    actual_resolution_days: Optional[float] = None
    feedback_score: Optional[int] = None     # 1–5 satisfaction


# ─────────────────────────────────────────────
# Officer Schema
# ─────────────────────────────────────────────

class Officer(BaseModel):
    officer_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    department: Department
    skills: List[str] = Field(default_factory=list)
    expertise_keywords: List[str] = Field(default_factory=list)
    location: Optional[Location] = None
    availability: OfficerAvailability = OfficerAvailability.AVAILABLE
    active_complaints: int = 0
    max_complaints: int = 10
    avg_resolution_days: float = 7.0
    success_rate: float = 0.85               # 0–1
    languages: List[str] = Field(default_factory=lambda: ["en"])
    embedding: Optional[List[float]] = None  # profile embedding
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def workload_ratio(self) -> float:
        return self.active_complaints / max(self.max_complaints, 1)

    @property
    def is_available(self) -> bool:
        return (
            self.availability == OfficerAvailability.AVAILABLE
            and self.active_complaints < self.max_complaints
        )


# ─────────────────────────────────────────────
# Pipeline Output Schema
# ─────────────────────────────────────────────

class OfficerMatch(BaseModel):
    officer: Officer
    similarity_score: float
    workload_adjusted_score: float
    rank: int
    explanation: str


class SimilarComplaint(BaseModel):
    complaint_id: str
    text_snippet: str
    similarity_score: float
    priority: Optional[Priority]
    eta_days: Optional[float]
    resolution_notes: Optional[str]


class RoutingResult(BaseModel):
    complaint_id: str
    assigned_officer: OfficerMatch
    alternative_officers: List[OfficerMatch]
    priority: Priority
    priority_confidence: float
    eta_days: float
    similar_complaints: List[SimilarComplaint]
    processing_time_ms: float
    explanation: Dict[str, str] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)