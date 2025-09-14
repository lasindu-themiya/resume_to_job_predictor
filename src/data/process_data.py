"""
Script to process and merge the downloaded resume datasets from Kaggle.
"""
import pandas as pd
from pathlib import Path
from loguru import logger
import re

def clean_text(text):
    """
    Cleans the input text by removing special characters, extra whitespace, and converting to lowercase.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_data():
    """
    Loads, merges, and cleans the raw resume datasets into a single file.
    """
    logger.info("Starting data processing...")
    raw_data_path = Path("data/raw")
    processed_data_path = Path("data/processed")
    processed_data_path.mkdir(exist_ok=True)

    all_dfs = []

    # 1. Load "updated-resume-dataset"
    try:
        df1_path = raw_data_path / "updated-resume-dataset" / "UpdatedResumeDataSet.csv"
        df1 = pd.read_csv(df1_path)
        # Columns are already 'Category', 'Resume'
        all_dfs.append(df1)
        logger.info(f"Loaded 'updated-resume-dataset' with {len(df1)} records.")
    except FileNotFoundError:
        logger.warning(f"Dataset not found: {df1_path}. Please run `make download_data`.")

    # 2. Load "resume-dataset"
    try:
        df2_path = raw_data_path / "resume-dataset" / "UpdatedResumeDataSet.csv"
        df2 = pd.read_csv(df2_path)
        df2 = df2.rename(columns={"Resume_str": "Resume"}) # Rename column to match
        df2 = df2[["Category", "Resume"]] # Keep only necessary columns
        all_dfs.append(df2)
        logger.info(f"Loaded 'resume-dataset' with {len(df2)} records.")
    except FileNotFoundError:
        logger.warning(f"Dataset not found: {df2_path}. Please run `make download_data`.")

    if not all_dfs:
        logger.error("No dataframes were loaded. Exiting.")
        return

    # 3. Concatenate, clean, and save
    df = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total records after merging: {len(df)}")

    df["Resume"] = df["Resume"].apply(clean_text)
    df.dropna(subset=["Resume", "Category"], inplace=True)
    df = df[df["Resume"] != ""]

    output_path = processed_data_path / "processed_resumes.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Processed data saved to {output_path}. Final records: {len(df)}")

if __name__ == "__main__":
    process_data()
