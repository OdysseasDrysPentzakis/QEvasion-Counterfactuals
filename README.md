# QEvasion Dataset Prediction Setup

This project loads the QEvasion dataset from Hugging Face and uses a local RoBERTa model to predict response clarity and evasion labels.

## Setup

### Prerequisites
- Python 3.8+
- Virtual environment activated
- Required packages installed (see `requirements.txt`)

### Files Created
- `predict_qevasion.py` - Main prediction pipeline
- `test_setup.py` - Test script to verify setup
- `requirements.txt` - Python dependencies
- `README.md` - This documentation

## Usage

### 1. Test the Setup
First, verify everything is working correctly:

```bash
# Activate virtual environment
source venv/bin/activate

# Run test script
python test_setup.py
```

This will test:
- RoBERTa model loading
- QEvasion dataset loading  
- Single prediction functionality

### 2. Run Full Predictions
Once the test passes, run the full prediction pipeline:

```bash
# Activate virtual environment
source venv/bin/activate

# Run prediction script
python predict_qevasion.py
```

The script will:
1. Load the QEvasion dataset from Hugging Face
2. Load your local RoBERTa model
3. Ask you to choose prediction target:
   - Test set (308 samples)
   - Train set (3448 samples) 
   - Limited samples for testing
4. Run predictions on all selected samples
5. Analyze and save results

### 3. Output Files
The script generates:
- `qevasion_predictions.csv` - Full results with predictions
- `qevasion_predictions_summary.txt` - Summary statistics

## Dataset Information

The QEvasion dataset contains:
- **Train samples**: 3,448
- **Test samples**: 308
- **Features**: Question-answer pairs from political interviews
- **Labels**: 
  - `label`: Single annotation field containing the response classification
  - `question`: Sub-question extracted from interview
  - `interview_answer`: The full response to the question

## Model Information

Your RoBERTa model:
- **Architecture**: RoBERTaForSequenceClassification
- **Classes**: 11 labels (LABEL_0 through LABEL_10)
- **Input**: Combined question and answer text
- **Output**: Predicted label with confidence score

## Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**: The script automatically detects and uses GPU if available, falls back to CPU
2. **Memory Issues**: For large datasets, consider processing in batches or using fewer samples
3. **Token Length**: Text is automatically truncated to 512 tokens (RoBERTa limit)

### Getting Help

If you encounter issues:
1. Run `python test_setup.py` to identify problems
2. Check that all required packages are installed
3. Verify the RoBERTa model files are complete
4. Ensure internet connection for dataset loading

## Example Output

```
QEvasion Dataset Prediction Pipeline
========================================
Using device: cuda
Loading tokenizer and model...
Model loaded with 11 classes
Available labels: ['LABEL_0', 'LABEL_1', ..., 'LABEL_10']

Loading QEvasion dataset...
Dataset loaded successfully!
Train samples: 3448
Test samples: 308

Predicting on 308 samples from test split...
100%|████████████| 308/308 [XX:XX<00:00, X.XXit/s]

Prediction completed! Processed 308 samples.

==================================================
PREDICTION ANALYSIS
==================================================
Total samples predicted: 308
Average confidence: 0.823
Confidence std: 0.156

Predicted label distribution:
  LABEL_2: 45 (14.6%)
  LABEL_1: 38 (12.3%)
  LABEL_5: 42 (13.6%)
  ...

Results saved to: qevasion_predictions.csv
Summary saved to: qevasion_predictions_summary.txt
```
