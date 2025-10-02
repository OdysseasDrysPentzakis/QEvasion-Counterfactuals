#!/usr/bin/env python3
"""
Batch Counterfactual Analysis
Runs counterfactual generation on 100 samples and creates a comprehensive report
"""

import os
import json
import random
from datetime import datetime
from main_counterfactual_pipeline import CounterfactualPipeline

def run_batch_analysis(num_samples=100, random_seed=42):
    """
    Run counterfactual generation on multiple samples and generate a report.
    
    Args:
        num_samples: Number of samples to process
        random_seed: Random seed for reproducibility
    """
    
    print(f"🚀 Starting Batch Counterfactual Analysis")
    print(f"📊 Processing {num_samples} samples")
    print(f"🎲 Random seed: {random_seed}")
    print("=" * 60)
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    
    # Initialize pipeline
    print("🔧 Initializing counterfactual pipeline...")
    pipeline = CounterfactualPipeline()
    
    # Run batch analysis
    print(f"⚡ Running counterfactual generation on {num_samples} samples...")
    results = pipeline.run_batch_analysis(num_samples=num_samples)
    
    # Generate comprehensive report
    print(f"📝 Generating comprehensive report...")
    report = generate_comprehensive_report(results, num_samples, random_seed)
    
    # Save report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = f"batch_analysis_report_{timestamp}.json"
    markdown_file = f"batch_analysis_report_{timestamp}.md"
    
    # Save JSON report
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # Save Markdown report
    with open(markdown_file, 'w', encoding='utf-8') as f:
        f.write(generate_markdown_report(report))
    
    print(f"✅ Analysis complete!")
    print(f"📁 JSON report saved to: {report_file}")
    print(f"📄 Markdown report saved to: {markdown_file}")
    
    return report, results

def generate_comprehensive_report(results, num_samples, random_seed):
    """Generate a comprehensive analysis report."""
    
    # Basic statistics
    total_processed = len(results)
    successful_generations = sum(1 for r in results if r.get('success', False))
    successful_predictions = sum(1 for r in results if r.get('counterfactual_prediction') is not None)
    
    # Evasion change analysis
    evasion_changes = []
    
    for result in results:
        if result.get('original_prediction') and result.get('counterfactual_prediction'):
            orig_evasion = result['original_prediction']
            cf_evasion = result['counterfactual_prediction']
            
            evasion_changes.append({
                'original': result['original_prediction'],
                'counterfactual': result['counterfactual_prediction'],
                'evasion_changed': orig_evasion != cf_evasion
            })
            
            if orig_evasion != cf_evasion:
                evasion_changes.append((orig_evasion, cf_evasion))
    
    # Calculate success rates
    overall_success_rate = successful_generations / total_processed if total_processed > 0 else 0
    prediction_success_rate = successful_predictions / total_processed if total_processed > 0 else 0
    
    # Evasion change analysis
    evasion_success_rate = len(evasion_changes) / total_processed if total_processed > 0 else 0
    
    # Most common transformations
    from collections import Counter
    evasion_transformations = Counter(evasion_changes)
    clarity_transformations = Counter(clarity_changes)
    
    # Quality analysis (based on length and similarity)
    quality_metrics = []
    for result in results:
        if result.get('original_answer') and result.get('counterfactual'):
            orig_len = len(result['original_answer'])
            cf_len = len(result['counterfactual'])
            length_ratio = cf_len / orig_len if orig_len > 0 else 0
            
            quality_metrics.append({
                'original_length': orig_len,
                'counterfactual_length': cf_len,
                'length_ratio': length_ratio,
                'success': result.get('success', False)
            })
    
    # Average quality metrics
    avg_length_ratio = sum(q['length_ratio'] for q in quality_metrics) / len(quality_metrics) if quality_metrics else 0
    
    # Error analysis
    errors = [r for r in results if r.get('error')]
    error_types = Counter(e['error'] for e in errors)
    
    report = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'num_samples_requested': num_samples,
            'num_samples_processed': total_processed,
            'random_seed': random_seed
        },
        'overall_statistics': {
            'total_processed': total_processed,
            'successful_generations': successful_generations,
            'successful_predictions': successful_predictions,
            'overall_success_rate': overall_success_rate,
            'prediction_success_rate': prediction_success_rate,
            'evasion_success_rate': evasion_success_rate
        },
        'transformation_analysis': {
            'total_label_changes': len(label_changes),
            'clarity_changes': len(clarity_changes),
            'evasion_changes': len(evasion_changes),
            'most_common_evasion_transformations': dict(evasion_transformations.most_common(10)),
            'most_common_clarity_transformations': dict(clarity_transformations.most_common(10))
        },
        'quality_metrics': {
            'average_length_ratio': avg_length_ratio,
            'quality_samples': len(quality_metrics)
        },
        'error_analysis': {
            'total_errors': len(errors),
            'error_types': dict(error_types)
        },
        'detailed_results': results
    }
    
    return report

def generate_markdown_report(report):
    """Generate a markdown version of the report."""
    
    md = f"""# Batch Counterfactual Analysis Report

## 📊 Overview
- **Timestamp:** {report['metadata']['timestamp']}
- **Samples Requested:** {report['metadata']['num_samples_requested']}
- **Samples Processed:** {report['metadata']['num_samples_processed']}
- **Random Seed:** {report['metadata']['random_seed']}

## 🎯 Success Rates
- **Overall Success Rate:** {report['overall_statistics']['overall_success_rate']:.1%}
- **Prediction Success Rate:** {report['overall_statistics']['prediction_success_rate']:.1%}
- **Evasion Change Success Rate:** {report['overall_statistics']['evasion_success_rate']:.1%}

## 🔄 Transformation Analysis
- **Total Label Changes:** {report['transformation_analysis']['total_label_changes']}
- **Clarity Changes:** {report['transformation_analysis']['clarity_changes']}
- **Evasion Changes:** {report['transformation_analysis']['evasion_changes']}

### Most Common Evasion Transformations
"""
    
    for transformation, count in report['transformation_analysis']['most_common_evasion_transformations'].items():
        md += f"- {transformation[0]} → {transformation[1]}: {count} times\n"
    
    md += "\n### Most Common Clarity Transformations\n"
    for transformation, count in report['transformation_analysis']['most_common_clarity_transformations'].items():
        md += f"- {transformation[0]} → {transformation[1]}: {count} times\n"
    
    md += f"""
## 📏 Quality Metrics
- **Average Length Ratio:** {report['quality_metrics']['average_length_ratio']:.2f}
- **Quality Samples Analyzed:** {report['quality_metrics']['quality_samples']}

## ❌ Error Analysis
- **Total Errors:** {report['error_analysis']['total_errors']}

### Error Types
"""
    
    for error_type, count in report['error_analysis']['error_types'].items():
        md += f"- {error_type}: {count} occurrences\n"
    
    md += f"""
## 📋 Detailed Results
The complete detailed results are available in the JSON report.

## 🎯 Key Insights
1. **Success Rate:** {report['overall_statistics']['overall_success_rate']:.1%} of samples successfully generated counterfactuals
2. **Evasion Changes:** {report['transformation_analysis']['evasion_changes']} out of {report['metadata']['num_samples_processed']} samples changed evasion style
3. **Most Effective Transformations:** {list(report['transformation_analysis']['most_common_evasion_transformations'].keys())[:3]}

---
*Report generated on {report['metadata']['timestamp']}*
"""
    
    return md

def main():
    """Main function to run batch analysis."""
    
    # You can modify these parameters
    NUM_SAMPLES = 100
    RANDOM_SEED = 42
    
    print(f"🎯 Running batch counterfactual analysis...")
    print(f"📊 Samples: {NUM_SAMPLES}")
    print(f"🎲 Seed: {RANDOM_SEED}")
    print()
    
    try:
        report, results = run_batch_analysis(num_samples=NUM_SAMPLES, random_seed=RANDOM_SEED)
        
        # Print quick summary
        print(f"\n🎉 Quick Summary:")
        print(f"  • Processed: {report['metadata']['num_samples_processed']} samples")
        print(f"  • Success Rate: {report['overall_statistics']['overall_success_rate']:.1%}")
        print(f"  • Evasion Changes: {report['transformation_analysis']['evasion_changes']}")
        print(f"  • Most Common: {list(report['transformation_analysis']['most_common_evasion_transformations'].keys())[0] if report['transformation_analysis']['most_common_evasion_transformations'] else 'None'}")
        
    except Exception as e:
        print(f"❌ Error during batch analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
