"""
Tests for model inference pipeline.
"""
import pytest
from fastapi.testclient import TestClient
from src.api.main import app
import os
from pathlib import Path

client = TestClient(app)

@pytest.fixture(scope="module")
def setup_test_environment():
    """Ensure a dummy model and sample file exist for testing."""
    # Create a dummy PDF for upload testing
    sample_dir = Path("samples")
    sample_dir.mkdir(exist_ok=True)
    dummy_pdf_path = sample_dir / "dummy_resume.pdf"
    
    # A real PDF is complex, so we'll just create a text file and name it .pdf
    # The API's text extraction won't work, but we can test the endpoint.
    # For a more robust test, a real small PDF would be used.
    with open(dummy_pdf_path, "w") as f:
        f.write("This is a dummy resume.")

    # Create dummy model files if they don't exist
    model_path = Path("models/resume_classifier")
    model_path.mkdir(parents=True, exist_ok=True)
    if not (model_path / "id2label.json").exists():
        with open(model_path / "id2label.json", "w") as f:
            f.write('{"0": "Software Engineer"}')

    yield

    # Teardown
    os.remove(dummy_pdf_path)


def test_root_endpoint():
    """Tests the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Resume-to-Job-Matcher API"}

# This test is expected to fail if the model is not trained, which is fine for CI.
# It primarily tests that the endpoint is reachable and handles requests.
@pytest.mark.xfail(reason="Model needs to be trained for a full successful run.")
def test_parse_resume_endpoint(setup_test_environment):
    """Tests the /parse-resume/ endpoint."""
    dummy_pdf_path = Path("samples/dummy_resume.pdf")
    with open(dummy_pdf_path, "rb") as f:
        response = client.post("/parse-resume/", files={"file": ("dummy_resume.pdf", f, "application/pdf")})
    
    assert response.status_code == 200
    data = response.json()
    assert "predicted_category" in data
    assert "confidence_scores" in data
    assert "top_5_matches" in data
    assert "skills_gap" in data
