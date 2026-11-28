"""Single source of truth for the ML feature contract (names, types, ranges, defaults).

Used by: ml_tool.py (validation), mock_tools.py, the agent wrapper in tools/__init__.py,
and the memory layer (which features may be saved in a student's profile).
Documented for the team in docs/contracts.md section 1.
"""
from __future__ import annotations

from typing import Any

# The 4 features the student MUST provide (the agent asks if they are missing).
KEY_FEATURES: tuple[str, ...] = (
    "Hours_Studied", "Attendance", "Previous_Scores", "Tutoring_Sessions",
)

# Numeric features -> (min, max) inclusive. Validation limits, not learned values.
NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "Hours_Studied": (0, 100),
    "Attendance": (0, 100),
    "Previous_Scores": (0, 100),
    "Tutoring_Sessions": (0, 30),
    "Sleep_Hours": (0, 24),
    "Physical_Activity": (0, 40),
}

# Categorical features -> allowed values (exact spelling used when the model was trained).
CATEGORIES: dict[str, tuple[str, ...]] = {
    "Parental_Involvement": ("Low", "Medium", "High"),
    "Access_to_Resources": ("Low", "Medium", "High"),
    "Extracurricular_Activities": ("Yes", "No"),
    "Motivation_Level": ("Low", "Medium", "High"),
    "Internet_Access": ("Yes", "No"),
    "Family_Income": ("Low", "Medium", "High"),
    "Teacher_Quality": ("Low", "Medium", "High"),
    "School_Type": ("Public", "Private"),
    "Peer_Influence": ("Positive", "Neutral", "Negative"),
    "Learning_Disabilities": ("Yes", "No"),
    "Parental_Education_Level": ("High School", "College", "Postgraduate"),
    "Distance_from_Home": ("Near", "Moderate", "Far"),
    "Gender": ("Male", "Female"),
}

# Baseline values for the OPTIONAL features. Always disclosed to the student
# (the tool returns them as data["assumed_defaults"]).
DEFAULT_SECONDARY: dict[str, Any] = {
    "Parental_Involvement": "Medium",
    "Access_to_Resources": "Medium",
    "Extracurricular_Activities": "Yes",
    "Sleep_Hours": 7,
    "Motivation_Level": "Medium",
    "Internet_Access": "Yes",
    "Family_Income": "Medium",
    "Teacher_Quality": "Medium",
    "School_Type": "Public",
    "Peer_Influence": "Neutral",
    "Physical_Activity": 3,
    "Learning_Disabilities": "No",
    "Parental_Education_Level": "College",
    "Distance_from_Home": "Near",
    "Gender": "Male",
}

ALL_FEATURES: tuple[str, ...] = tuple(
    [*KEY_FEATURES, *DEFAULT_SECONDARY.keys()]
)


def normalize_features(features: dict) -> dict:
    """Fix harmless formatting: 'medium' -> 'Medium', numeric strings -> numbers."""
    fixed: dict[str, Any] = {}
    for name, value in features.items():
        if name in CATEGORIES and isinstance(value, str):
            lookup = {c.lower(): c for c in CATEGORIES[name]}
            fixed[name] = lookup.get(value.strip().lower(), value)
        elif name in NUMERIC_RANGES and isinstance(value, str):
            try:
                number = float(value.strip())
                fixed[name] = int(number) if number.is_integer() else number
            except ValueError:
                fixed[name] = value
        else:
            fixed[name] = value
    return fixed
