"""
Tests for data processing scripts.
"""
import os
import pandas as pd
from pathlib import Path
import pytest
from src.data.process_data import clean_text, process_data

@pytest.fixture(scope="module")
def setup_test_data():
    """Create dummy raw data for testing."""
    raw_data_path = Path("data/raw")
    (raw_data_path / "resume_screening").mkdir(exist_ok=True)
    (raw_data_path / "resume_classification").mkdir(exist_ok=True)

    screening_data = {
        "Resume_str": ["This is a resume for a software engineer.", "Another resume for a data scientist."],
        "Category": ["Software Engineer", "Data Scientist"]
    }
    classification_data = {
        "resume_text": ["Project manager resume.", "HR resume here."],
        "category": ["Project Manager", "HR"]
    }

    pd.DataFrame(screening_data).to_csv(raw_data_path / "resume_screening" / "Resume.csv", index=False)
    pd.DataFrame(classification_data).to_csv(raw_data_path / "resume_classification" / "Resume.csv", index=False)

    yield

    # Teardown
    os.remove(raw_data_path / "resume_screening" / "Resume.csv")
    os.remove(raw_data_path / "resume_classification" / "Resume.csv")


def test_clean_text():
    """Tests the text cleaning function."""
    text = "  This is a TEST resume with http://example.com and 123 numbers!!  "
    cleaned = clean_text(text)
    assert cleaned == "this is a test resume with and numbers"

def test_process_data(setup_test_data):
    """Tests the data processing and merging script."""
    process_data()
    processed_file = Path("data/processed/processed_resumes.csv")
    assert processed_file.exists()

    df = pd.read_csv(processed_file)
    assert len(df) == 4
    assert "Resume" in df.columns
    assert "Category" in df.columns
    assert df["Resume"].iloc[0] == "this is a resume for a software engineer"
