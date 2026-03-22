# Customer Support Ticket Automation Pipeline

An NLP-powered automation system for customer support ticket classification and response generation using DistilBERT and the Banking77 dataset.

##  Project Overview

This project implements an end-to-end pipeline that:
1. **Classifies** customer support queries into 77 banking-related categories
2. **Generates** appropriate automated responses based on classification
3. **Prioritizes** tickets based on urgency
4. **Flags** low-confidence predictions for human review
5. **Provides** a web interface for easy interaction

##  Features

- **DistilBERT Classification**: Fast and accurate query classification using fine-tuned DistilBERT
- **Automated Response Generation**: Context-aware responses for each category
- **Priority Assignment**: Automatic ticket prioritization (High/Medium/Low)
- **Confidence Scoring**: Transparent confidence metrics for each prediction
- **Batch Processing**: Handle multiple queries simultaneously
- **Web Interface**: User-friendly Flask-based web application
- **RESTful API**: Easy integration with existing systems
- **Statistics Dashboard**: Track pipeline performance and metrics

##  Project Structure

```
D:\NLP\Project\
├── train.csv                      # Training data (Banking77)
├── test.csv                       # Test data
├── categories.json                # Category labels
├── requirements.txt               # Python dependencies
├── data_preprocessing.py          # Data preparation module
├── train_model.py                 # DistilBERT training script
├── classifier.py                  # Classification pipeline
├── response_generator.py          # Response generation module
├── automation_pipeline.py         # Complete automation pipeline
├── app.py                         # Flask web application
├── README.md                      # This file
├── models/                        # Trained models directory
│   ├── best_model/               # Saved DistilBERT model
│   ├── label_mapping.json        # Label encodings
│   └── training_history.json     # Training metrics
├── templates/                     # HTML templates
│   └── index.html                # Web interface
└── responses.json                 # Response templates

```

##  Getting Started

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, but recommended for training)

### Installation

1. **Install dependencies:**
```powershell
pip install -r requirements.txt
```

### Training the Model

1. **Prepare the data:**
```powershell
python data_preprocessing.py
```

2. **Train DistilBERT classifier:**
```powershell
python train_model.py
```

This will:
- Load and preprocess the Banking77 dataset
- Fine-tune DistilBERT on the training data
- Save the best model to `models/best_model/`
- Generate training metrics and history

Training typically takes 15-30 minutes depending on your hardware.

### Using the Pipeline

#### Command Line Interface

**Single Query Classification:**
```powershell
python classifier.py
```

**Complete Pipeline with Response Generation:**
```powershell
python automation_pipeline.py
```

#### Web Interface

**Start the Flask application:**
```powershell
python app.py
```

Then open your browser and navigate to: `http://localhost:5000`

#### API Usage

**Classify a single query:**
```python
from automation_pipeline import TicketAutomationPipeline

pipeline = TicketAutomationPipeline()
ticket = pipeline.process_query("Where is my card? I haven't received it yet.")

print(f"Category: {ticket['classification']['category']}")
print(f"Response: {ticket['response']}")
print(f"Priority: {ticket['priority']}")
```

**Batch processing:**
```python
queries = [
    "I want to change my PIN",
    "My card was stolen",
    "How do I activate my card?"
]

tickets = pipeline.process_batch(queries)
```

##  API Endpoints

### POST /api/classify
Classify a single query
```json
{
  "query": "I haven't received my card yet",
  "user_id": "optional_user_id"
}
```

### POST /api/batch
Classify multiple queries
```json
{
  "queries": ["query1", "query2", "query3"]
}
```

### GET /api/statistics
Get pipeline statistics

### GET /api/tickets/priority/{priority}
Get tickets by priority (high/medium/low)

### GET /api/tickets/review
Get tickets flagged for human review

##  Model Details

### Architecture
- **Base Model**: DistilBERT (distilbert-base-uncased)
- **Task**: Multi-class classification (77 categories)
- **Parameters**: ~66M
- **Max Sequence Length**: 128 tokens

### Training Configuration
- **Optimizer**: AdamW
- **Learning Rate**: 2e-5
- **Batch Size**: 16
- **Epochs**: 3
- **Validation Split**: 15%

### Performance Metrics
After training, you can find detailed metrics in `models/training_history.json`

##  Dataset Information

**Banking77** is a dataset for intent detection in banking:
- **Training Samples**: ~10,000 queries
- **Test Samples**: ~3,000 queries
- **Categories**: 77 banking-related intents
- **Language**: English

Categories include:
- Card-related queries (arrival, activation, linking)
- Payment issues (declined, not recognized)
- Account management (PIN change, identity verification)
- Transfers and top-ups
- Security concerns (lost/stolen cards)

##  Customization

### Adding Custom Responses

Edit `responses.json` to customize automated responses:

```json
{
  "category_name": {
    "response": "Your custom response text",
    "actions": ["Action 1", "Action 2"],
    "priority": "high|medium|low"
  }
}
```

### Adjusting Confidence Thresholds

In `automation_pipeline.py`, modify the threshold for human review:

```python
if classification['confidence'] < 0.7:  # Change this value
    ticket["needs_human_review"] = True
```

##  Example Queries

Try these example queries:

1. "Where is my card? I ordered it 2 weeks ago"
2. "I need to change my PIN number"
3. "My card payment was declined at the store"
4. "How do I activate my new card?"
5. "Someone stole my card, what should I do?"
6. "I don't recognize a payment on my account"
7. "How can I link my card to the app?"
8. "My balance hasn't updated after a transfer"

##  Use Cases

This pipeline can be used for:
- **Automated Ticket Routing**: Route tickets to appropriate departments
- **First-Line Support**: Provide instant responses to common queries
- **Ticket Prioritization**: Automatically prioritize urgent issues
- **Support Analytics**: Track common customer issues and trends
- **Chatbot Integration**: Use as backend for customer support chatbots
- **Training Tool**: Help new support agents learn common queries

##  Contributing

Feel free to extend this project by:
- Adding more sophisticated response generation (e.g., using GPT models)
- Implementing multi-language support
- Creating a feedback loop for continuous improvement
- Adding more detailed analytics and reporting
- Integrating with ticketing systems (Zendesk, Freshdesk, etc.)

##  Acknowledgments

- Banking77 dataset: [Casanueva et al., 2020]
- Hugging Face Transformers library
- DistilBERT: Sanh et al., 2019

##  Support

For issues or questions about this project, please review the code comments and documentation.

---
