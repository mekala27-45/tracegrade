"""Deterministic grading for fixed tool call traces."""

from .core import (
    EvidenceClaim,
    FreshnessCase,
    GeneralizationCase,
    GradeReport,
    TraceError,
    grade_evidence,
    grade_freshness,
    grade_generalization,
    grade_many,
    grade_trace,
    input_hash,
    load_evidence_claims,
    load_freshness,
    load_generalization,
    load_trace,
    parse_freshness,
    parse_generalization,
)

__all__ = [
    "EvidenceClaim",
    "FreshnessCase",
    "GeneralizationCase",
    "GradeReport",
    "TraceError",
    "grade_evidence",
    "grade_freshness",
    "grade_generalization",
    "grade_many",
    "grade_trace",
    "input_hash",
    "load_evidence_claims",
    "load_freshness",
    "load_generalization",
    "load_trace",
    "parse_freshness",
    "parse_generalization",
]
__version__ = "0.7.0"
