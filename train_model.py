"""
DistilBERT Model Training Script
Trains a DistilBERT classifier on Banking77 dataset
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json
import os
from data_preprocessing import DataPreprocessor


class Banking77Dataset(Dataset):
    """Custom Dataset for Banking77"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class DistilBERTTrainer:
    """Trainer for DistilBERT model"""
    
    def __init__(self, num_labels, model_name='distilbert-base-uncased', max_length=128):
        self.num_labels = num_labels
        self.model_name = model_name
        self.max_length = max_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        self.model.to(self.device)
    
    def create_data_loader(self, texts, labels, batch_size=16, shuffle=True):
        """Create DataLoader for training/evaluation"""
        dataset = Banking77Dataset(
            texts=texts.values,
            labels=labels.values,
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle
        )
    
    def train_epoch(self, data_loader, optimizer, scheduler):
        """Train for one epoch"""
        self.model.train()
        losses = []
        predictions = []
        true_labels = []
        
        progress_bar = tqdm(data_loader, desc="Training")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Track metrics
            losses.append(loss.item())
            predictions.extend(torch.argmax(logits, dim=1).cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': np.mean(losses)})
        
        accuracy = accuracy_score(true_labels, predictions)
        return np.mean(losses), accuracy
    
    def evaluate(self, data_loader):
        """Evaluate model"""
        self.model.eval()
        losses = []
        predictions = []
        true_labels = []
        
        progress_bar = tqdm(data_loader, desc="Evaluating")
        
        with torch.no_grad():
            for batch in progress_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                losses.append(loss.item())
                predictions.extend(torch.argmax(logits, dim=1).cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        accuracy = accuracy_score(true_labels, predictions)
        return np.mean(losses), accuracy, predictions, true_labels
    
    def train(self, train_loader, val_loader, epochs=3, learning_rate=2e-5):
        """Complete training loop"""
        print(f"\n=== Starting Training ===")
        print(f"Epochs: {epochs}")
        print(f"Learning rate: {learning_rate}")
        
        # Optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )
        
        best_val_accuracy = 0
        history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
        for epoch in range(epochs):
            print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
            
            # Train
            train_loss, train_accuracy = self.train_epoch(train_loader, optimizer, scheduler)
            
            # Validate
            val_loss, val_accuracy, _, _ = self.evaluate(val_loader)
            
            # Save history
            history['train_loss'].append(train_loss)
            history['train_accuracy'].append(train_accuracy)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            
            print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
            
            # Save best model
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                self.save_model('models/best_model')
                print(f"✓ New best model saved! (Accuracy: {val_accuracy:.4f})")
        
        return history
    
    def save_model(self, save_path):
        """Save model and tokenizer"""
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"Model saved to {save_path}")
    
    def load_model(self, model_path):
        """Load saved model"""
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        self.model.to(self.device)
        print(f"Model loaded from {model_path}")


def main():
    """Main training pipeline"""
    # Prepare data
    print("=== Data Preparation ===")
    preprocessor = DataPreprocessor()
    data = preprocessor.prepare_data()
    
    # Save label mappings
    os.makedirs('models', exist_ok=True)
    with open('models/label_mapping.json', 'w') as f:
        json.dump({
            'label_to_category': data['label_to_category'],
            'category_to_label': data['category_to_label']
        }, f, indent=2)
    
    # Initialize trainer
    print("\n=== Model Initialization ===")
    trainer = DistilBERTTrainer(num_labels=data['num_labels'])
    
    # Create data loaders
    train_loader = trainer.create_data_loader(
        data['train']['text'],
        data['train']['label'],
        batch_size=16,
        shuffle=True
    )
    
    val_loader = trainer.create_data_loader(
        data['val']['text'],
        data['val']['label'],
        batch_size=16,
        shuffle=False
    )
    
    test_loader = trainer.create_data_loader(
        data['test']['text'],
        data['test']['label'],
        batch_size=16,
        shuffle=False
    )
    
    # Train model
    history = trainer.train(
        train_loader,
        val_loader,
        epochs=3,
        learning_rate=2e-5
    )
    
    # Evaluate on test set
    print("\n=== Final Evaluation on Test Set ===")
    test_loss, test_accuracy, predictions, true_labels = trainer.evaluate(test_loader)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Save training history
    with open('models/training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n=== Training Complete ===")
    print("Model saved in 'models/best_model' directory")


if __name__ == "__main__":
    main()
