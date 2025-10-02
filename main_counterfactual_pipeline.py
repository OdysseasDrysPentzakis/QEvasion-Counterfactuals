#!/usr/bin/env python3
"""
Main Counterfactual Generation Pipeline
Orchestrates the complete process: predict original -> generate counterfactual -> predict counterfactual
"""

import os
import sys
import json
import pandas as pd
import random
from datasets import load_dataset
from typing import Dict, List, Tuple, Optional

# Add components to path
sys.path.append('components')

from predictor import QEvasionPredictor
from counterfactual_generator import CounterfactualGenerator, load_aws_credentials

class CounterfactualPipeline:
    """Main pipeline for counterfactual generation and evaluation."""
    
    def __init__(self, model_path: str = "roberta_model"):
        """Initialize the pipeline."""
        print("Initializing Counterfactual Pipeline...")
        
        # Initialize components
        self.predictor = QEvasionPredictor(model_path)
        
        # Initialize AWS components
        try:
            aws_credentials = load_aws_credentials()
            model_id = aws_credentials.get('model_id', 'anthropic.claude-3-sonnet-20240229-v1:0')
            self.counterfactual_generator = CounterfactualGenerator(aws_credentials, model_id)
            self.aws_available = True
            print("✓ AWS Bedrock configured successfully")
        except Exception as e:
            print(f"⚠ AWS Bedrock not available: {e}")
            self.aws_available = False
        
        print("Pipeline initialized successfully!")
    
    def load_sample(self, sample_index: int = 0, split: str = 'test') -> Dict:
        """Load a single sample from the dataset."""
        print(f"Loading sample {sample_index} from {split} split...")
        
        dataset = load_dataset("ailsntua/QEvasion")
        sample = dataset[split][sample_index]
        
        return {
            'index': sample_index,
            'question': sample['question'],
            'answer': sample['interview_answer'],
            'split': split
        }
    
    def predict_original(self, sample: Dict) -> Dict:
        """Step 1: Predict labels for the original sample."""
        print("\n=== STEP 1: Predicting Original Sample ===")
        
        question = sample['question']
        answer = sample['answer']
        
        print(f"Question: {question}")
        print(f"Answer: {answer[:100]}...")
        
        # Predict with RoBERTa model
        prediction = self.predictor.predict_single(question, answer)
        
        print(f"✓ Predicted Clarity: {prediction['clarity_label']}")
        print(f"✓ Predicted Evasion: {prediction['evasion_label']}")
        print(f"✓ Confidence: {prediction['confidence']:.3f}")
        
        return {
            'sample': sample,
            'prediction': prediction,
            'original_clarity': prediction['clarity_label'],
            'original_evasion': prediction['evasion_label']
        }
    
    def generate_counterfactual(self, original_result: Dict, target_evasion: str) -> Dict:
        """Step 2: Generate counterfactual response."""
        print(f"\n=== STEP 2: Generating Counterfactual ===")
        
        if not self.aws_available:
            print("❌ AWS Bedrock not available - cannot generate counterfactual")
            return None
        
        sample = original_result['sample']
        current_evasion = original_result['original_evasion']
        
        print(f"Transformation: {current_evasion} -> {target_evasion}")
        
        # Generate counterfactual
        counterfactual_answer = self.counterfactual_generator.generate_counterfactual(
            question=sample['question'],
            original_answer=sample['answer'],
            current_evasion=current_evasion,
            target_evasion=target_evasion
        )
        
        if not counterfactual_answer:
            print("❌ Failed to generate counterfactual")
            return None
        
        print(f"✓ Generated counterfactual: {counterfactual_answer}")
        
        return {
            'question': sample['question'],
            'answer': counterfactual_answer,
            'target_evasion': target_evasion
        }
    
    def predict_counterfactual(self, counterfactual_data: Dict) -> Dict:
        """Step 3: Predict labels for the counterfactual."""
        print(f"\n=== STEP 3: Predicting Counterfactual ===")
        
        question = counterfactual_data['question']
        answer = counterfactual_data['answer']
        
        print(f"Question: {question}")
        print(f"Counterfactual Answer: {answer}")
        
        # Predict with RoBERTa model
        prediction = self.predictor.predict_single(question, answer)
        
        print(f"✓ Predicted Clarity: {prediction['clarity_label']}")
        print(f"✓ Predicted Evasion: {prediction['evasion_label']}")
        print(f"✓ Confidence: {prediction['confidence']:.3f}")
        
        return {
            'counterfactual_data': counterfactual_data,
            'prediction': prediction,
            'counterfactual_clarity': prediction['clarity_label'],
            'counterfactual_evasion': prediction['evasion_label']
        }
    
    def analyze_results(self, original_result: Dict, counterfactual_result: Dict) -> Dict:
        """Analyze the results and determine if the counterfactual achieved its goal."""
        print(f"\n=== ANALYSIS ===")
        
        original_clarity = original_result['original_clarity']
        original_evasion = original_result['original_evasion']
        counterfactual_clarity = counterfactual_result['counterfactual_clarity']
        counterfactual_evasion = counterfactual_result['counterfactual_evasion']
        
        target_evasion = counterfactual_result['counterfactual_data']['target_evasion']
        
        # Check if target was achieved
        target_achieved = counterfactual_evasion == target_evasion
        
        # Check if labels changed (this is what we care about)
        evasion_changed = original_evasion != counterfactual_evasion
        
        # Overall success is based on whether the evasion label changed at all
        overall_success = evasion_changed
        
        analysis = {
            'original': {
                'evasion': original_evasion
            },
            'target': {
                'evasion': target_evasion
            },
            'achieved': {
                'evasion': counterfactual_evasion
            },
            'success': {
                'target_achieved': target_achieved,
                'evasion_changed': evasion_changed,
                'overall_success': overall_success
            },
            'changes': {
                'evasion_changed': evasion_changed
            }
        }
        
        # Print analysis
        print(f"Original Evasion: {original_evasion}")
        print(f"Target Evasion: {target_evasion}")
        print(f"Achieved Evasion: {counterfactual_evasion}")
        print(f"Target Achieved: {'✓' if target_achieved else '❌'}")
        print(f"Evasion Changed: {'✓' if evasion_changed else '❌'}")
        print(f"Overall Success: {'✓' if overall_success else '❌'} (Label changed)")
        
        return analysis
    
    def run_full_pipeline(self, sample_index: int = 0, target_evasion: str = None) -> Dict:
        """Run the complete counterfactual generation pipeline."""
        print("=" * 60)
        print("COUNTERFACTUAL GENERATION PIPELINE")
        print("=" * 60)
        
        # Step 1: Load sample and predict original
        sample = self.load_sample(sample_index)
        original_result = self.predict_original(sample)
        
        # Focus only on evasion changes since the classifier only predicts evasion labels
        if target_evasion is None:
            # Get all available evasion labels
            all_evasions = self.predictor.get_available_labels()['evasion_labels']
            # Filter out the current evasion
            other_evasions = [e for e in all_evasions if e != original_result['original_evasion']]
            if other_evasions:
                # Randomly select from available evasions
                target_evasion = random.choice(other_evasions)
                print(f"✓ Randomly selected target evasion: {target_evasion}")
            else:
                print(f"⚠ No other evasion available - this should not happen!")
                return {'error': 'No alternative evasion labels available'}
        
        # Step 2: Generate counterfactual
        counterfactual_data = self.generate_counterfactual(original_result, target_evasion)
        
        if counterfactual_data is None:
            return {'error': 'Failed to generate counterfactual'}
        
        # Step 3: Predict counterfactual
        counterfactual_result = self.predict_counterfactual(counterfactual_data)
        
        # Step 4: Analyze results
        analysis = self.analyze_results(original_result, counterfactual_result)
        
        # Compile full results
        results = {
            'sample_info': sample,
            'original_result': original_result,
            'counterfactual_result': counterfactual_result,
            'analysis': analysis
        }
        
        # Save results (disabled to avoid creating individual JSON files)
        # self.save_results(results, f'pipeline_results_sample_{sample_index}.json')
        
        return results
    
    def save_results(self, results: Dict, filename: str):
        """Save pipeline results to JSON file."""
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Results saved to {filename}")
    
    def run_batch_analysis(self, num_samples: int = 5) -> List[Dict]:
        """Run pipeline on multiple samples."""
        print(f"Running batch analysis on {num_samples} samples...")
        print("Mode: Evasion-only targeting")
        
        results = []
        for i in range(num_samples):
            print(f"\n--- Processing Sample {i+1}/{num_samples} ---")
            try:
                result = self.run_full_pipeline(sample_index=i)
                results.append(result)
            except Exception as e:
                print(f"Error processing sample {i}: {e}")
                results.append({'error': str(e), 'sample_index': i})
        
        # Save batch results
        filename = 'batch_evasion_only_results.json'
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✓ Batch results saved to {filename}")
        
        return results

def main():
    """Main function to run the pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Counterfactual Generation Pipeline')
    parser.add_argument('--sample', type=int, default=0, help='Sample index to process')
    parser.add_argument('--batch', type=int, default=None, help='Number of samples for batch processing')
    parser.add_argument('--target-evasion', type=str, default=None, help='Target evasion label')
    parser.add_argument('--random-seed', type=int, default=None, help='Random seed for reproducible target selection')
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility if specified
    if args.random_seed is not None:
        random.seed(args.random_seed)
        print(f"✓ Random seed set to: {args.random_seed}")
    
    # Initialize pipeline
    pipeline = CounterfactualPipeline()
    
    if args.batch:
        # Batch processing
        results = pipeline.run_batch_analysis(args.batch)
        print(f"\nBatch processing completed. Processed {len(results)} samples.")
    else:
        # Single sample processing
        result = pipeline.run_full_pipeline(
            sample_index=args.sample,
            target_evasion=args.target_evasion
        )
        
        if 'error' not in result:
            print("\n✓ Pipeline completed successfully!")
        else:
            print(f"\n❌ Pipeline failed: {result['error']}")

if __name__ == "__main__":
    main()
