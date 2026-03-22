"""
Query Classification Pipeline
Handles inference for customer support queries using trained DistilBERT model
"""

import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import json
import os


class SupportTicketClassifier:
    """Classifier for customer support queries"""
    
    def __init__(self, model_path='models/best_model', label_mapping_path='models/label_mapping.json'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model and tokenizer
        print(f"Loading model from {model_path}...")
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Load label mappings
        with open(label_mapping_path, 'r') as f:
            mappings = json.load(f)
            # Convert string keys back to integers for label_to_category
            self.label_to_category = {int(k): v for k, v in mappings['label_to_category'].items()}
            self.category_to_label = mappings['category_to_label']
        
        print(f"Model loaded successfully! Device: {self.device}")
        print(f"Number of categories: {len(self.label_to_category)}")
    
    def predict(self, query, return_probabilities=False, top_k=3):
        """
        Classify a single query
        
        Args:
            query: User query string
            return_probabilities: If True, return confidence scores
            top_k: Number of top predictions to return
            
        Returns:
            Dictionary with prediction results
        """
        # Tokenize
        encoding = self.tokenizer(
            query,
            add_special_tokens=True,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        # Move to device
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
        
        # Get top predictions
        top_probs, top_indices = torch.topk(probabilities, k=min(top_k, len(self.label_to_category)))
        top_probs = top_probs.cpu().numpy()[0]
        top_indices = top_indices.cpu().numpy()[0]
        
        # Get predicted category
        predicted_label = top_indices[0]
        predicted_category = self.label_to_category[predicted_label]
        confidence = float(top_probs[0])
        
        result = {
            'query': query,
            'predicted_category': predicted_category,
            'confidence': confidence,
            'label': int(predicted_label)
        }
        
        if return_probabilities:
            result['top_predictions'] = [
                {
                    'category': self.label_to_category[int(idx)],
                    'confidence': float(prob),
                    'label': int(idx)
                }
                for idx, prob in zip(top_indices, top_probs)
            ]
        
        return result
    
    def predict_batch(self, queries, batch_size=16):
        """
        Classify multiple queries
        
        Args:
            queries: List of query strings
            batch_size: Batch size for processing
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i in range(0, len(queries), batch_size):
            batch = queries[i:i + batch_size]
            
            # Tokenize batch
            encodings = self.tokenizer(
                batch,
                add_special_tokens=True,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)
            
            # Process results
            predictions = torch.argmax(probabilities, dim=1).cpu().numpy()
            confidences = torch.max(probabilities, dim=1).values.cpu().numpy()
            
            for query, pred, conf in zip(batch, predictions, confidences):
                results.append({
                    'query': query,
                    'predicted_category': self.label_to_category[int(pred)],
                    'confidence': float(conf),
                    'label': int(pred)
                })
        
        return results


if __name__ == "__main__":
    # Test the classifier
    classifier = SupportTicketClassifier()
    
    # Test queries
    test_queries = [
        "Where is my card? I haven't received it yet.",
        "How do I activate my new card?",
        "I want to change my PIN number",
        "My card payment was declined",
        "How can I transfer money to another account?"
    ]
    
    print("\n=== Testing Classifier ===\n")
    
    for query in test_queries:
        result = classifier.predict(query, return_probabilities=True, top_k=3)
        
        print(f"Query: {result['query']}")
        print(f"Predicted Category: {result['predicted_category']}")
        print(f"Confidence: {result['confidence']:.4f}")
        
        if 'top_predictions' in result:
            print("Top 3 Predictions:")
            for i, pred in enumerate(result['top_predictions'], 1):
                print(f"  {i}. {pred['category']}: {pred['confidence']:.4f}")
        
        print("-" * 80)
