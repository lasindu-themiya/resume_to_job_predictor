"""
Fine-tunes a sentence-transformer model for resume classification.
"""
from sentence_transformers import SentenceTransformer, InputExample
from loguru import logger
import pandas as pd
from pathlib import Path
import torch
from sklearn.model_selection import train_test_split
from torch.nn import CrossEntropyLoss
from tqdm import tqdm
from torch.utils.data import DataLoader
import json

# Constants
PROCESSED_DATA_PATH = Path("data/processed/processed_resumes.csv")
MODEL_OUTPUT_PATH = Path("models/resume_classifier")
MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
BATCH_SIZE = 16
EPOCHS = 7

def collate_fn(batch):
    """Custom collate function for InputExample objects."""
    texts = [item.texts[0] for item in batch]
    labels = [item.label for item in batch]
    return texts, labels

def train_model():
    """
    Fine-tunes a sentence-transformer model on the processed resume data for classification.
    """
    logger.info("Starting model training...")
    MODEL_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    if not PROCESSED_DATA_PATH.exists():
        logger.error(
            f"Processed data not found at {PROCESSED_DATA_PATH}. "
            "Please run `make process_data` first."
        )
        return

    df = pd.read_csv(PROCESSED_DATA_PATH)
    df["label"] = pd.factorize(df["Category"])[0]
    num_labels = len(df["label"].unique())

    # Use CUDA if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # 2. Split data
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["Category"]
    )

    # 3. Create InputExamples and Dataloaders
    train_examples = [
        InputExample(texts=[row["Resume"]], label=row["label"])
        for _, row in train_df.iterrows()
    ]
    val_examples = [
        InputExample(texts=[row["Resume"]], label=row["label"])
        for _, row in val_df.iterrows()
    ]
    
    train_dataloader = DataLoader(
        train_examples, 
        shuffle=True, 
        batch_size=BATCH_SIZE,
        collate_fn=collate_fn
    )
    val_dataloader = DataLoader(
        val_examples, 
        shuffle=False, 
        batch_size=BATCH_SIZE,
        collate_fn=collate_fn
    )

    logger.info(f"Training samples: {len(train_examples)}")
    logger.info(f"Validation samples: {len(val_examples)}")

    # 4. Initialize Model and Classifier
    model = SentenceTransformer(MODEL_NAME, device=device)
    classifier = torch.nn.Linear(model.get_sentence_embedding_dimension(), num_labels).to(device)
    loss_fn = CrossEntropyLoss()
    optimizer = torch.optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=2e-4)

    # 5. Manual Training Loop
    logger.info("Starting fine-tuning...")
    for epoch in range(EPOCHS):
        model.train()
        classifier.train()
        total_loss = 0
        
        for texts, labels in tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
            labels = torch.tensor(labels, dtype=torch.long).to(device)

            # Fix: Clone embeddings and enable gradients
            embeddings = model.encode(
                texts, convert_to_tensor=True, show_progress_bar=False
            )
            embeddings = embeddings.clone().detach().requires_grad_(True)
            
            logits = classifier(embeddings)
            loss = loss_fn(logits, labels)
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        avg_train_loss = total_loss / len(train_dataloader)
        logger.info(f"Epoch {epoch + 1} - Average Training Loss: {avg_train_loss:.4f}")

        # Evaluation
        model.eval()
        classifier.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for texts, labels in tqdm(val_dataloader, desc="Evaluating"):
                labels = torch.tensor(labels, dtype=torch.long).to(device)

                embeddings = model.encode(
                    texts, convert_to_tensor=True, show_progress_bar=False
                )
                embeddings = embeddings.clone().detach()
                
                logits = classifier(embeddings)
                predictions = torch.argmax(logits, dim=1)
                
                total += labels.size(0)
                correct += (predictions == labels).sum().item()

        accuracy = correct / total
        logger.info(f"Epoch {epoch + 1} - Validation Accuracy: {accuracy:.4f}")

    # 6. Save the fine-tuned model and classifier
        # 6. Save the fine-tuned model and classifier
    model.save(str(MODEL_OUTPUT_PATH))
    torch.save(classifier.state_dict(), MODEL_OUTPUT_PATH / "classifier.pt")
    
    # Create label mapping (integer index -> category name)
    label_mapping = dict(enumerate(df["Category"].unique()))
    
    # Save as JSON for API compatibility
    with open(MODEL_OUTPUT_PATH / "id2label.json", "w") as f:
        json.dump(label_mapping, f, indent=2)
    
    # Also save as PT for backup
    torch.save(label_mapping, MODEL_OUTPUT_PATH / "label_mapping.pt")
    
    logger.info(f"Model training complete. Model saved to {MODEL_OUTPUT_PATH}")
    logger.info(f"Label mapping saved: {label_mapping}")

if __name__ == "__main__":
    train_model()
