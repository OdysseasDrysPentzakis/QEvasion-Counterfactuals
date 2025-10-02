#!/usr/bin/env python3
"""
Counterfactual Generation Component
Uses AWS Bedrock (Claude) to generate counterfactual responses.
"""

import os
import json
import yaml
import boto3
from botocore.config import Config
from typing import Dict, List, Tuple, Optional
import time
from llm_prompter import LLMPrompter

class BedrockClient:
    """Client for communicating with AWS Bedrock Claude models."""
    
    def __init__(self, model_id: str, aws_credentials: Dict):
        """Initialize the Bedrock client."""
        # Configure with longer timeouts and retry settings
        config = Config(
            read_timeout=120,  # Increase read timeout to 2 minutes
            connect_timeout=60,  # Increase connect timeout to 1 minute
            retries={'max_attempts': 3}  # Add retry logic
        )
        
        self.client = boto3.client(
            'bedrock-runtime',
            aws_access_key_id=aws_credentials['aws_access_key_id'],
            aws_secret_access_key=aws_credentials['aws_secret_access_key'],
            region_name=aws_credentials['region_name'],
            config=config
        )
        self.model_id = model_id

    def invoke_bedrock(self, prompt: str, max_tokens: int = 512, max_retries: int = 3) -> str:
        """Invoke Bedrock model with the given prompt."""
        
        for attempt in range(max_retries):
            try:
                print(f"Attempting Bedrock call (attempt {attempt + 1}/{max_retries})...")
                
                body = json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": max_tokens,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": 0.8,
                    "top_p": 1.0
                })

                response = self.client.invoke_model(
                    modelId=self.model_id,
                    body=body
                )

                response_body = json.loads(response.get('body').read())
                result = response_body['content'][0]['text']
                
                print(f"Bedrock call successful on attempt {attempt + 1}")
                return result
                
            except Exception as e:
                print(f"Error in invoke_bedrock (attempt {attempt + 1}): {e}")
                
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5  # Exponential backoff: 5s, 10s, 15s
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"All {max_retries} attempts failed")
                    return ""
        
        return ""

class CounterfactualGenerator:
    """Main class for generating counterfactual responses."""
    
    def __init__(self, aws_credentials: Dict, model_id: str):
        """Initialize the counterfactual generator."""
        self.bedrock_client = BedrockClient(model_id, aws_credentials)
        self.prompter = LLMPrompter()
        
        # Get taxonomy from prompter
        categories = self.prompter.get_available_categories()
        self.clarity_categories = categories['clarity_categories']
        self.evasion_categories = categories['evasion_categories']
        self.clarity_to_evasion_mapping = categories['clarity_to_evasion_mapping']
    
    def generate_counterfactual(self, question: str, original_answer: str, 
                              current_evasion: str, target_evasion: str) -> str:
        """Generate a counterfactual response."""
        
        # Create the prompt using the prompter
        prompt = self.prompter.create_counterfactual_prompt(
            question=question,
            original_answer=original_answer,
            current_evasion=current_evasion,
            target_evasion=target_evasion
        )
        
        print(f"Generating counterfactual: {current_evasion} -> {target_evasion}")
        
        # Call Bedrock
        response = self.bedrock_client.invoke_bedrock(prompt, max_tokens=300)
        
        # Clean up the response
        if response:
            # Remove any extra text and get just the counterfactual
            lines = response.strip().split('\n')
            for line in lines:
                if line.strip() and not line.startswith('Original') and not line.startswith('Counterfactual'):
                    return line.strip()
            
            # Fallback: return the whole response cleaned
            return response.strip()
        
        return ""
    
    def classify_with_llm(self, question: str, answer: str) -> Tuple[str, str]:
        """Use LLM for classification using few-shot learning."""
        
        # Create the few-shot prompt using the prompter
        prompt = self.prompter.create_few_shot_classification_prompt(
            question=question,
            answer=answer
        )
        
        # Call Bedrock
        response = self.bedrock_client.invoke_bedrock(prompt, max_tokens=100)
        
        # Parse the response
        clarity_pred = None
        evasion_pred = None
        
        if response:
            lines = response.strip().split('\n')
            for line in lines:
                if line.startswith('CLARITY:'):
                    clarity_pred = line.replace('CLARITY:', '').strip()
                elif line.startswith('EVASION:'):
                    evasion_pred = line.replace('EVASION:', '').strip()
        
        return clarity_pred, evasion_pred
    
    def get_valid_targets(self, current_clarity: str, current_evasion: str) -> List[Tuple[str, str]]:
        """Get valid target clarity/evasion combinations."""
        return self.prompter.get_valid_targets(current_clarity, current_evasion)
    
    def generate_custom_counterfactual(self, question: str, original_answer: str,
                                     transformation_type: str, 
                                     additional_instructions: str = "") -> str:
        """Generate a counterfactual with custom transformation type."""
        
        # Create custom prompt using the prompter
        prompt = self.prompter.create_custom_counterfactual_prompt(
            question=question,
            original_answer=original_answer,
            transformation_type=transformation_type,
            additional_instructions=additional_instructions
        )
        
        print(f"Generating custom counterfactual: {transformation_type}")
        
        # Call Bedrock
        response = self.bedrock_client.invoke_bedrock(prompt, max_tokens=300)
        
        # Clean up the response
        if response:
            lines = response.strip().split('\n')
            for line in lines:
                if line.strip() and not line.startswith('Original') and not line.startswith('Counterfactual'):
                    return line.strip()
            return response.strip()
        
        return ""
    
    def analyze_counterfactual(self, question: str, original_answer: str, 
                             counterfactual_answer: str) -> str:
        """Analyze the difference between original and counterfactual."""
        
        # Create analysis prompt using the prompter
        prompt = self.prompter.create_analysis_prompt(original_answer, counterfactual_answer)
        
        print("Analyzing counterfactual differences...")
        
        # Call Bedrock
        response = self.bedrock_client.invoke_bedrock(prompt, max_tokens=400)
        
        return response if response else ""
    
    def evaluate_counterfactual(self, question: str, original_answer: str,
                              counterfactual_answer: str, 
                              expected_clarity: str, expected_evasion: str) -> str:
        """Evaluate the quality of a counterfactual."""
        
        # Create evaluation prompt using the prompter
        prompt = self.prompter.create_evaluation_prompt(
            question=question,
            original_answer=original_answer,
            counterfactual_answer=counterfactual_answer,
            expected_clarity=expected_clarity,
            expected_evasion=expected_evasion
        )
        
        print("Evaluating counterfactual quality...")
        
        # Call Bedrock
        response = self.bedrock_client.invoke_bedrock(prompt, max_tokens=400)
        
        return response if response else ""
    
    def save_counterfactual(self, original_data: Dict, counterfactual_data: Dict, filename: str):
        """Save counterfactual generation results."""
        result = {
            'original': original_data,
            'counterfactual': counterfactual_data,
            'transformation': {
                'clarity': f"{original_data['clarity_label']} -> {counterfactual_data['clarity_label']}",
                'evasion': f"{original_data['evasion_label']} -> {counterfactual_data['evasion_label']}"
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"Counterfactual results saved to {filename}")

def load_aws_credentials():
    """Load AWS credentials from config file."""
    with open(os.path.join('config', 'aws_keys.yaml')) as f:
        return yaml.safe_load(f)

if __name__ == "__main__":
    # Test the counterfactual generator
    try:
        aws_credentials = load_aws_credentials()
        model_id = aws_credentials.get('model_id', 'anthropic.claude-3-sonnet-20240229-v1:0')
        
        generator = CounterfactualGenerator(aws_credentials, model_id)
        
        # Test counterfactual generation
        test_question = "Do you support this policy?"
        test_answer = "Yes, I fully support this policy."
        
        counterfactual = generator.generate_counterfactual(
            question=test_question,
            original_answer=test_answer,
            current_clarity="Clear Reply",
            current_evasion="Explicit",
            target_clarity="Ambivalent",
            target_evasion="General"
        )
        
        print("Test counterfactual generation:")
        print(f"Original: {test_answer}")
        print(f"Counterfactual: {counterfactual}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure AWS credentials are configured in config/aws_keys.yaml")
