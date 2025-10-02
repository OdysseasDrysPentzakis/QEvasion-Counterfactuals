#!/usr/bin/env python3
"""
LLM Prompter Component
Handles prompt creation and management for LLM interactions.
"""

import os
import yaml
import sys
from typing import Dict, List, Tuple, Optional

# Add parent directory to path to import prompt_templates
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompt_templates import get_counterfactual_prompt

class LLMPrompter:
    """Handles prompt creation and management for LLM interactions."""
    
    def __init__(self, config_path: str = "config/prompts.yaml"):
        """Initialize the prompter with configuration."""
        self.config_path = config_path
        self._load_config()
    
    def _load_config(self):
        """Load prompt configurations from YAML file."""
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Extract prompt templates
        self.counterfactual_prompt_template = self.config['counterfactual_prompts']['main']
        self.few_shot_prompt_template = self.config['counterfactual_prompts']['few_shot_classification']
        
        # Extract taxonomy
        self.clarity_categories = self.config['clarity_categories']
        self.evasion_categories = self.config['evasion_categories']
        self.clarity_to_evasion_mapping = self.config['clarity_to_evasion_mapping']
    
    def create_counterfactual_prompt(self, question: str, original_answer: str, 
                                   current_evasion: str, target_evasion: str) -> str:
        """Create a counterfactual generation prompt using the single prompt function."""
        
        return get_counterfactual_prompt(
            question=question,
            original_answer=original_answer,
            current_evasion=current_evasion,
            target_evasion=target_evasion
        )
    
    def create_few_shot_classification_prompt(self, question: str, answer: str) -> str:
        """Create a few-shot classification prompt."""
        
        return self.few_shot_prompt_template.format(
            question=question,
            answer=answer[:200] + "..." if len(answer) > 200 else answer
        )
    
    def create_custom_counterfactual_prompt(self, question: str, original_answer: str,
                                          transformation_type: str, 
                                          additional_instructions: str = "") -> str:
        """Create a custom counterfactual prompt with specific transformation type."""
        
        base_prompt = f"""You are tasked with generating alternative responses to interview questions.

Original Question: "{question}"
Original Answer: "{original_answer}"

Transformation Type: {transformation_type}

Generate a counterfactual answer that:
1. {transformation_type.lower()}
2. Maintains the same general topic and context
3. Sounds natural and realistic for a political interview
4. Is approximately the same length as the original
{additional_instructions}

Counterfactual Answer:"""
        
        return base_prompt
    
    def create_analysis_prompt(self, original_text: str, counterfactual_text: str) -> str:
        """Create a prompt for analyzing the difference between original and counterfactual."""
        
        prompt = f"""Analyze the differences between these two interview responses:

Original: "{original_text}"

Counterfactual: "{counterfactual_text}"

Please identify:
1. Key differences in content
2. Differences in tone or style
3. How the counterfactual changes the meaning
4. Whether the counterfactual sounds natural

Analysis:"""
        
        return prompt
    
    def create_batch_counterfactual_prompt(self, samples: List[Dict]) -> str:
        """Create a prompt for generating multiple counterfactuals in batch."""
        
        prompt = "Generate counterfactual responses for the following interview samples:\n\n"
        
        for i, sample in enumerate(samples, 1):
            prompt += f"Sample {i}:\n"
            prompt += f"Question: {sample['question']}\n"
            prompt += f"Answer: {sample['answer']}\n"
            prompt += f"Target: {sample.get('target_clarity', 'N/A')}/{sample.get('target_evasion', 'N/A')}\n\n"
        
        prompt += """For each sample, generate a counterfactual response that achieves the target classification while maintaining naturalness.

Format your response as:
Sample 1: [counterfactual response]
Sample 2: [counterfactual response]
..."""
        
        return prompt
    
    def create_evaluation_prompt(self, question: str, original_answer: str, 
                               counterfactual_answer: str, 
                               expected_clarity: str, expected_evasion: str) -> str:
        """Create a prompt for evaluating counterfactual quality."""
        
        prompt = f"""Evaluate the quality of this counterfactual generation:

Question: "{question}"

Original Answer: "{original_answer}"
Expected Classification: {expected_clarity}/{expected_evasion}

Counterfactual Answer: "{counterfactual_answer}"

Please evaluate:
1. Does the counterfactual achieve the target classification?
2. Is it natural and realistic?
3. Does it maintain topic relevance?
4. What are the main differences?
5. Rate overall quality (1-10)

Evaluation:"""
        
        return prompt
    
    def get_available_categories(self) -> Dict:
        """Get available clarity and evasion categories."""
        return {
            'clarity_categories': self.clarity_categories,
            'evasion_categories': self.evasion_categories,
            'clarity_to_evasion_mapping': self.clarity_to_evasion_mapping
        }
    
    def get_valid_targets(self, current_clarity: str, current_evasion: str) -> List[Tuple[str, str]]:
        """Get valid target clarity/evasion combinations."""
        valid_targets = []
        
        for clarity in self.clarity_categories:
            if clarity != current_clarity:
                for evasion in self.clarity_to_evasion_mapping[clarity]:
                    valid_targets.append((clarity, evasion))
        
        return valid_targets
    
    def create_prompt_variations(self, base_prompt: str, variations: List[str]) -> List[str]:
        """Create multiple variations of a prompt."""
        prompt_variations = []
        
        for variation in variations:
            modified_prompt = base_prompt + f"\n\nAdditional instruction: {variation}"
            prompt_variations.append(modified_prompt)
        
        return prompt_variations
    
    def save_prompt_to_file(self, prompt: str, filename: str):
        """Save a prompt to a text file for inspection."""
        with open(filename, 'w') as f:
            f.write(prompt)
        print(f"Prompt saved to {filename}")
    
    def reload_config(self):
        """Reload configuration from file."""
        self._load_config()
        print("Configuration reloaded successfully")

if __name__ == "__main__":
    # Test the prompter
    prompter = LLMPrompter()
    
    # Test counterfactual prompt
    counterfactual_prompt = prompter.create_counterfactual_prompt(
        question="Do you support this policy?",
        original_answer="Yes, I fully support this policy.",
        current_clarity="Clear Reply",
        current_evasion="Explicit",
        target_clarity="Ambivalent",
        target_evasion="General"
    )
    
    print("Counterfactual Prompt:")
    print(counterfactual_prompt)
    print("\n" + "="*50 + "\n")
    
    # Test few-shot prompt
    few_shot_prompt = prompter.create_few_shot_classification_prompt(
        question="What is your position on this issue?",
        answer="I'm not going to comment on that."
    )
    
    print("Few-Shot Classification Prompt:")
    print(few_shot_prompt)
    print("\n" + "="*50 + "\n")
    
    # Test available categories
    categories = prompter.get_available_categories()
    print("Available Categories:")
    print(f"Clarity: {categories['clarity_categories']}")
    print(f"Evasion: {categories['evasion_categories']}")
