"""
Main API file for the Resume-to-Job-Matcher.
"""
import json
from pathlib import Path
from typing import List

import fitz  # PyMuPDF
import torch
from fastapi import FastAPI, File, UploadFile
from loguru import logger
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --- Configuration and Model Loading ---
# --- Configuration and Model Loading ---
MODEL_PATH = Path("models/resume_classifier")
model = None
classifier = None
id2label = None

if not MODEL_PATH.exists():
    logger.warning(f"Model directory not found at {MODEL_PATH}")
elif not (MODEL_PATH / "id2label.json").exists():
    logger.warning(f"Label mapping not found at {MODEL_PATH / 'id2label.json'}")
else:
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load sentence transformer
        model = SentenceTransformer(str(MODEL_PATH), device=device)
        
        # Load classifier head
        classifier = torch.nn.Linear(
            model.get_sentence_embedding_dimension(), 
            25  # Adjust based on your number of categories
        ).to(device)
        classifier.load_state_dict(
            torch.load(MODEL_PATH / "classifier.pt", map_location=device)
        )
        classifier.eval()
        
        # Load label mapping
        with open(MODEL_PATH / "id2label.json") as f:
            id2label = json.load(f)
            
        logger.info(f"Model loaded successfully on {device}")
        logger.info(f"Categories: {list(id2label.values())}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        model = None
        classifier = None
        id2label = None

# --- Pydantic Models ---
class Prediction(BaseModel):
    job_category: str
    confidence: float

class SkillGap(BaseModel):
    skill: str
    description: str

class ApiResponse(BaseModel):
    predicted_category: str
    confidence_scores: List[Prediction]
    top_5_matches: List[str]
    skills_gap: List[SkillGap]

# --- FastAPI App ---
app = FastAPI(
    title="Resume-to-Job-Matcher API",
    description="API for predicting job categories from resumes.",
    version="1.0.0",
)

@app.get("/")
def read_root():
    """Root endpoint providing basic API information."""
    return {"message": "Welcome to the Resume-to-Job-Matcher API"}

@app.post("/parse-resume/", response_model=ApiResponse)
async def parse_resume(file: UploadFile = File(...)):
    """Parse PDF resume and predict job category."""
    
    if not model or not classifier or not id2label:
        return {
            "error": "Model not loaded. Please run 'make train' first."
        }

    # 1. Extract text from PDF
    pdf_bytes = await file.read()
    text = ""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()

    if not text.strip():
        return {"error": "Could not extract text from PDF"}

    # 2. Run inference with proper classifier
    with torch.no_grad():
        # Get embeddings
        resume_embedding = model.encode(text, convert_to_tensor=True)
        
        # Get predictions from classifier
        logits = classifier(resume_embedding.unsqueeze(0))
        probabilities = torch.softmax(logits, dim=1)[0]
        
        # Convert to confidence scores
        confidence_scores = [
            Prediction(
                job_category=id2label[str(i)], 
                confidence=float(prob)
            )
            for i, prob in enumerate(probabilities)
        ]
        confidence_scores.sort(key=lambda x: x.confidence, reverse=True)

    predicted_category = confidence_scores[0].job_category

    # 3. Generate realistic job titles based on category
    job_titles_map = {
        "HR": ["HR Manager", "Recruiter", "HR Business Partner", "Talent Acquisition", "HR Generalist"],
        "Designer": ["UI/UX Designer", "Graphic Designer", "Product Designer", "Visual Designer", "Web Designer"],
        "Information-Technology": ["Software Developer", "Data Scientist", "DevOps Engineer", "IT Manager", "System Administrator"],
        "Teacher": ["High School Teacher", "Elementary Teacher", "Professor", "Training Specialist", "Education Coordinator"],
        "Advocate": ["Legal Counsel", "Corporate Lawyer", "Public Defender", "Legal Advisor", "Paralegal"],
        "Business-Development": ["Business Development Manager", "Sales Manager", "Account Manager", "Partnership Manager", "Growth Manager"],
        # Add more categories as needed
    }
    
    top_5_matches = job_titles_map.get(
        predicted_category, 
        [f"{predicted_category} Specialist", f"Senior {predicted_category}", f"{predicted_category} Manager", f"{predicted_category} Analyst", f"{predicted_category} Coordinator"]
    )

    # 4. Generate relevant skill gaps
    skills_gap = [
        SkillGap(skill="Communication", description="Strong written and verbal communication skills"),
        SkillGap(skill="Leadership", description="Team management and leadership experience"),
    ]

    return ApiResponse(
        predicted_category=predicted_category,
        confidence_scores=confidence_scores[:5],  # Top 5 only
        top_5_matches=top_5_matches,
        skills_gap=skills_gap
    )
