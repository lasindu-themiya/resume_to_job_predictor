.PHONY: all download_data process_data train evaluate api web

all: train api web

download_data:
	python src/data/download_data.py

process_data:
	python src/data/process_data.py

train: process_data
	python src/model/train_model.py

evaluate: train
	python src/model/evaluate_model.py

api: train
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000

web: train
	streamlit run src/web/app.py

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
