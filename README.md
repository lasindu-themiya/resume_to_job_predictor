# Resume-to-Job-Matcher

[![Build Status](https://github.com/your-username/your-repo/actions/workflows/main.yml/badge.svg)](https://github.com/your-username/your-repo/actions/workflows/main.yml)
[![Docker Pulls](https://img.shields.io/docker/pulls/your-username/your-repo.svg)](https://hub.docker.com/r/your-username/your-repo)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end system that matches resumes to suitable job categories using a transformer-based text classifier.

## Features

- **Data Ingestion**: Downloads and processes public resume datasets from Kaggle.
- **Model Training**: Fine-tunes a `sentence-transformers` model for job category classification.
- **REST API**: Exposes the trained model via a FastAPI backend.
- **Web Interface**: A simple Streamlit UI for uploading resumes and viewing predictions.
- **Containerized**: Fully containerized with Docker and Docker-Compose for easy deployment.

## Project Structure
```
.
├── .github/workflows/main.yml   # GitHub Actions CI workflow
├── data/
│   ├── raw/                     # Raw datasets from Kaggle
│   └── processed/               # Cleaned and merged data
├── models/                      # Trained model artifacts
├── samples/                     # Sample resumes for demo
├── src/
│   ├── api/                     # FastAPI application
│   ├── data/                    # Data processing scripts
│   ├── model/                   # Model training and evaluation scripts
│   └── web/                     # Streamlit web application
├── tests/                       # Pytest unit tests
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── README.md
└── requirements.txt
```

## Setup

### 1. Prerequisites

- Python 3.11
- Docker and Docker-Compose
- Kaggle account and API token (`kaggle.json`)

### 2. Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/your-repo.git
    cd your-repo
    ```

2.  **Set up Kaggle API:**
    - Download your `kaggle.json` from your Kaggle account settings.
    - Place the file in the project root directory or at `~/.kaggle/kaggle.json`. The script will automatically move it to the correct location.

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### 3. Running the Application

- **Download data:**
  ```bash
  make download_data
  ```

- **Train the model:**
  ```bash
  make train
  ```

- **Run API and Web UI with Docker-Compose:**
  ```bash
  make all
  ```
  - API will be available at `http://localhost:8000`
  - Web UI will be available at `http://localhost:8501`


## Extending the Project

- **Add More Data Sources**: Integrate with other job platforms or resume repositories.
- **Experiment with Different Models**: Try larger or more specialized transformer models for classification (e.g., `BERT`, `RoBERTa`).
- **Improve Skill Gap Analysis**: Implement a more sophisticated skill extraction and comparison mechanism.
- **Enhance Web UI**: Add features like user accounts, history of uploads, and more detailed visualizations.
- **Deploy to Cloud**: Write deployment scripts for cloud platforms like AWS, GCP, or Azure.
