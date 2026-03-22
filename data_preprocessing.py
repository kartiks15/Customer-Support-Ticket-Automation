"""
Data Preprocessing Module for Banking77 Dataset
Handles loading, cleaning, and preparing data for DistilBERT training
"""

import pandas as pd
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np


class DataPreprocessor:
    """Preprocess Banking77 dataset for classification"""
    
    def __init__(self, train_path='train.csv', test_path='test.csv', categories_path='categories.json'):
        self.train_path = train_path
        self.test_path = test_path
        self.categories_path = categories_path
        self.label_encoder = LabelEncoder()
        
    def load_data(self):
        """Load training and test data"""
        print("Loading data...")
        
        # Load training data
        train_df = pd.read_csv(self.train_path)
        
        # Load test data
        test_df = pd.read_csv(self.test_path)
        
        # Load categories
        with open(self.categories_path, 'r') as f:
            categories = json.load(f)
        
        print(f"Training samples: {len(train_df)}")
        print(f"Test samples: {len(test_df)}")
        print(f"Number of categories: {len(categories)}")
        
        return train_df, test_df, categories
    
    def preprocess(self, df):
        """Clean and preprocess text data"""
        print("Preprocessing data...")
        
        # Remove any null values
        df = df.dropna()
        
        # Strip whitespace
        df['text'] = df['text'].str.strip()
        df['category'] = df['category'].str.strip()
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        print(f"Samples after preprocessing: {len(df)}")
        return df
    
    def encode_labels(self, train_df, test_df):
        """Encode category labels to numeric format"""
        print("Encoding labels...")
        
        # Fit label encoder on training data
        self.label_encoder.fit(train_df['category'])
        
        # Transform both train and test
        train_df['label'] = self.label_encoder.transform(train_df['category'])
        test_df['label'] = self.label_encoder.transform(test_df['category'])
        
        print(f"Number of unique labels: {len(self.label_encoder.classes_)}")
        
        return train_df, test_df
    
    def create_validation_split(self, train_df, val_size=0.15, random_state=42):
        """Create validation split from training data"""
        print(f"Creating validation split ({val_size*100}%)...")
        
        train_data, val_data = train_test_split(
            train_df,
            test_size=val_size,
            random_state=random_state,
            stratify=train_df['label']
        )
        
        print(f"Training samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")
        
        return train_data, val_data
    
    def get_label_mapping(self):
        """Get mapping between labels and category names"""
        label_to_category = {i: label for i, label in enumerate(self.label_encoder.classes_)}
        category_to_label = {label: i for i, label in enumerate(self.label_encoder.classes_)}
        
        return label_to_category, category_to_label
    
    def prepare_data(self):
        """Complete data preparation pipeline"""
        # Load data
        train_df, test_df, categories = self.load_data()
        
        # Preprocess
        train_df = self.preprocess(train_df)
        test_df = self.preprocess(test_df)
        
        # Encode labels
        train_df, test_df = self.encode_labels(train_df, test_df)
        
        # Create validation split
        train_data, val_data = self.create_validation_split(train_df)
        
        # Get label mappings
        label_to_category, category_to_label = self.get_label_mapping()
        
        return {
            'train': train_data,
            'val': val_data,
            'test': test_df,
            'label_to_category': label_to_category,
            'category_to_label': category_to_label,
            'num_labels': len(self.label_encoder.classes_)
        }


if __name__ == "__main__":
    # Test the preprocessor
    preprocessor = DataPreprocessor()
    data = preprocessor.prepare_data()
    
    print("\n=== Data Preparation Complete ===")
    print(f"Training samples: {len(data['train'])}")
    print(f"Validation samples: {len(data['val'])}")
    print(f"Test samples: {len(data['test'])}")
    print(f"Number of labels: {data['num_labels']}")
    print(f"\nFirst few categories: {list(data['label_to_category'].values())[:5]}")
