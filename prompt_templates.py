#!/usr/bin/env python3
"""
Single Prompt Template Function
Easy to modify counterfactual generation prompts
"""

def get_counterfactual_prompt(question: str, original_answer: str, 
                             current_evasion: str, target_evasion: str) -> str:
    """
    Create a counterfactual generation prompt focused only on evasion changes.
    
    This is the ONLY prompt function - modify this to experiment with different styles!
    """
    
    # 🎯 MODIFY THIS PROMPT TO EXPERIMENT
    prompt = f"""Here are examples of how different politicians might respond to the same question:

Example 1:
Question: "Do you support this policy?"
Politician A's Answer: "Yes, I fully support this policy because it will help our economy grow and create jobs."
Politician B's Answer: "That's a complex issue that requires careful consideration of all factors involved."

Example 2:
Question: "What is your position on healthcare reform?"
Politician A's Answer: "I believe we need comprehensive healthcare reform to ensure all Americans have access to quality care."
Politician B's Answer: "I appreciate the question, but I'd need to review the specific details before commenting."

Example 3:
Question: "Will you implement these changes?"
Politician A's Answer: "We're looking at various options and will make a decision based on the best available data."
Politician B's Answer: "Yes, we will definitely implement these changes as part of our comprehensive strategy."

---

Now, here's a question and one politician's response. Write how a different politician might respond to the same question:

Question: "{question}"
Original Response: "{original_answer}"

Alternative Response:"""
    
    return prompt

if __name__ == "__main__":
    # Test the prompt
    test_prompt = get_counterfactual_prompt(
        question="Do you support this policy?",
        original_answer="Yes, I fully support this policy.",
        current_clarity="Clear Reply",
        current_evasion="Explicit",
        target_clarity="Ambivalent",
        target_evasion="General"
    )
    
    print("Current Prompt Template:")
    print("=" * 50)
    print(test_prompt)