"""
Script to download resume datasets from Kaggle.
"""
import os
import shutil
import zipfile
from pathlib import Path
from loguru import logger

def download_and_extract_data():
    """
    Downloads and extracts resume datasets from Kaggle.

    This script requires a `kaggle.json` file with API credentials.
    The file should be located at `~/.kaggle/kaggle.json` or in the project root.
    """
    logger.info("Starting data download and extraction from Kaggle...")

    # 1. Ensure Kaggle API credentials are in place
    kaggle_json_path_root = Path("kaggle.json")
    kaggle_json_path_home = Path.home() / ".kaggle" / "kaggle.json"

    if not kaggle_json_path_root.exists() and not kaggle_json_path_home.exists():
        logger.error(
            "Kaggle API credentials not found. Please place `kaggle.json` in the project root "
            "or in `~/.kaggle/`."
        )
        return

    if kaggle_json_path_root.exists() and not kaggle_json_path_home.exists():
        logger.info(f"Moving `kaggle.json` to {kaggle_json_path_home}")
        kaggle_json_path_home.parent.mkdir(exist_ok=True)
        shutil.move(str(kaggle_json_path_root), str(kaggle_json_path_home))
        kaggle_json_path_home.chmod(0o600)

    # 2. Import Kaggle API and authenticate
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except ImportError:
        logger.error("Kaggle API client not installed. Please run `pip install kaggle`.")
        return
    except Exception as e:
        logger.error(f"Failed to authenticate with Kaggle API: {e}")
        return

    # 3. Define datasets and download them
    datasets = {
        "updated-resume-dataset": "jillanisofttech/updated-resume-dataset",
        "resume-dataset": "gauravduttakiit/resume-dataset",
    }

    raw_data_path = Path("data/raw")
    raw_data_path.mkdir(parents=True, exist_ok=True)

    for name, path in datasets.items():
        logger.info(f"Downloading dataset: {name} from {path}")
        try:
            # Download the dataset files
            api.dataset_download_files(path, path=raw_data_path, unzip=False)
            
            # Construct the expected zip file path
            zip_file_path = raw_data_path / f"{path.split('/')[1]}.zip"

            if not zip_file_path.exists():
                 logger.warning(f"Could not find zip file at {zip_file_path}. Skipping extraction for {name}.")
                 continue

            # Create a directory for extraction
            extract_path = raw_data_path / name
            extract_path.mkdir(exist_ok=True)

            # Extract the zip file
            logger.info(f"Extracting {zip_file_path.name} to {extract_path}")
            with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
                zip_ref.extractall(extract_path)
            
            # Clean up the zip file
            os.remove(zip_file_path)
            logger.info(f"Removed archive: {zip_file_path.name}")

        except Exception as e:
            logger.error(f"Failed to download or extract {name}: {e}")
            logger.error("Please ensure you have accepted the terms of use on the Kaggle website for this dataset.")

    logger.info("Data download and extraction process completed.")

if __name__ == "__main__":
    download_and_extract_data()
