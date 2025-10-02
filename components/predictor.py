#!/usr/bin/env python3
"""
RoBERTa Model Prediction Component
Handles loading the model and making predictions on text samples.
"""

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List, Tuple, Optional
import yaml
import os

class QEvasionPredictor:
    """Predictor for QEvasion classification using the local RoBERTa model."""
    
    def __init__(self, model_path: str = "roberta_model"):
        """Initialize the predictor with the local RoBERTa model."""
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load label mappings from config
        self._load_label_mappings()
        
        # Load model and tokenizer
        self._load_model()
    
    def _load_label_mappings(self):
        """Load label mappings from prompts config."""
        config_path = os.path.join('config', 'prompts.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Map model labels to evasion categories
        self.model_to_evasion = {
            'LABEL_0': 'Claims ignorance',
            'LABEL_1': 'Partial/half-answer',
            'LABEL_2': 'Dodging',
            'LABEL_3': 'Declining to answer',
            'LABEL_4': 'General',
            'LABEL_5': 'Implicit',
            'LABEL_6': 'Contradictory',
            'LABEL_7': 'Explicit',
            'LABEL_8': 'Deflection',
            'LABEL_9': 'Clarification',
            'LABEL_10': 'Diffusion'
        }
        
        # Map evasion categories to clarity labels
        self.evasion_to_clarity = {
            'Explicit': 'Clear Reply',
            'Declining to answer': 'Clear Non-Reply',
            'Claims ignorance': 'Clear Non-Reply',
            'Clarification': 'Clear Non-Reply',
            'Implicit': 'Ambivalent',
            'Dodging': 'Ambivalent',
            'General': 'Ambivalent',
            'Deflection': 'Ambivalent',
            'Partial/half-answer': 'Ambivalent',
            'Contradictory': 'Ambivalent',
            'Diffusion': 'Ambivalent'
        }
    
    def _load_model(self):
        """Load the RoBERTa model and tokenizer."""
        print(f"Loading model from {self.model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")
    
    def predict_single(self, question: str, answer: str) -> Dict:
        """Predict labels for a single question-answer pair."""
        
        # Combine question and answer
        text = f"{question} [SEP] {answer}"
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            predicted_class_id = torch.argmax(logits, dim=-1).item()
            confidence = probabilities[0][predicted_class_id].item()
        
        # Map to labels
        predicted_label = f"LABEL_{predicted_class_id}"
        evasion_label = self.model_to_evasion.get(predicted_label, "Unknown")
        clarity_label = self.evasion_to_clarity.get(evasion_label, "Unknown")
        
        return {
            'predicted_class_id': predicted_class_id,
            'predicted_label': predicted_label,
            'evasion_label': evasion_label,
            'clarity_label': clarity_label,
            'confidence': confidence,
            'probabilities': probabilities[0].tolist()
        }
    
    def predict_batch(self, samples: List[Dict]) -> List[Dict]:
        """Predict labels for a batch of samples."""
        results = []
        
        for i, sample in enumerate(samples):
            print(f"Predicting sample {i+1}/{len(samples)}...")
            
            question = sample['question']
            answer = sample.get('interview_answer', sample.get('answer', ''))
            
            prediction = self.predict_single(question, answer)
            
            result = {
                'index': i,
                'question': question,
                'answer': answer,
                **prediction
            }
            
            results.append(result)
        
        return results
    
    def save_predictions(self, predictions: List[Dict], filename: str):
        """Save predictions to CSV file."""
        df = pd.DataFrame(predictions)
        df.to_csv(filename, index=False)
        print(f"Predictions saved to {filename}")
    
    def get_available_labels(self) -> Dict:
        """Get available clarity and evasion labels."""
        return {
            'clarity_labels': list(set(self.evasion_to_clarity.values())),
            'evasion_labels': list(self.model_to_evasion.values()),
            'model_to_evasion': self.model_to_evasion,
            'evasion_to_clarity': self.evasion_to_clarity
        }

if __name__ == "__main__":
    # Test the predictor
    predictor = QEvasionPredictor()
    
    # Test with a sample
    test_question = "Do you support this policy?"
    test_answer = "Yes, I fully support this policy."
    
    result = predictor.predict_single(test_question, test_answer)
    print("Test prediction result:")
    print(f"Question: {test_question}")
    print(f"Answer: {test_answer}")
    print(f"Predicted Clarity: {result['clarity_label']}")
    print(f"Predicted Evasion: {result['evasion_label']}")
    print(f"Confidence: {result['confidence']:.3f}")
