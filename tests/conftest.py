import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Small synthetic dataset mirroring the student-performance schema (src/config.py)."""
    rng = np.random.default_rng(42)
    n = 60
    grades = ["A", "B", "C", "D", "F"]

    df = pd.DataFrame(
        {
            "student_id": range(1, n + 1),
            "study_time_hours": rng.uniform(0, 10, n).round(2),
            "attendance_percent": rng.uniform(50, 100, n).round(2),
            "sleep_hours": rng.uniform(4, 9, n).round(2),
            "previous_grade": rng.uniform(40, 100, n).round(2),
            "gender": rng.choice(["Male", "Female"], n),
            "parental_education": rng.choice(
                ["High School", "Bachelor", "Master", "PhD"], n
            ),
            "internet_access": rng.choice(["Yes", "No"], n),
            "extracurricular_activities": rng.choice(["Yes", "No"], n),
            "part_time_job": rng.choice(["Yes", "No"], n),
            "final_grade": [grades[i % len(grades)] for i in range(n)],
        }
    )
    # final_exam_score derived so it correlates with study_time_hours, with noise
    df["final_exam_score"] = (
        40 + 4 * df["study_time_hours"] + 0.1 * df["previous_grade"] + rng.normal(0, 3, n)
    ).round(2)

    # a couple of missing values, as the real dataset has
    df.loc[df.index[:3], "parental_education"] = np.nan
    return df
