"""
Flask Web Application for Customer Support Ticket Automation
Provides a web interface for the automation pipeline
"""

from flask import Flask, render_template, request, jsonify
from automation_pipeline import TicketAutomationPipeline
import os

app = Flask(__name__)

# Initialize pipeline (will be loaded when first request comes in)
pipeline = None


def get_pipeline():
    """Lazy loading of pipeline"""
    global pipeline
    if pipeline is None:
        pipeline = TicketAutomationPipeline()
    return pipeline


@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')


@app.route('/api/classify', methods=['POST'])
def classify_query():
    """API endpoint to classify a query"""
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        
        if not query:
            return jsonify({'error': 'Query cannot be empty'}), 400
        
        # Get user ID if provided
        user_id = data.get('user_id', None)
        
        # Process query
        pipeline = get_pipeline()
        ticket = pipeline.process_query(query, user_id=user_id, return_details=True)
        
        return jsonify({
            'success': True,
            'ticket': ticket
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/batch', methods=['POST'])
def classify_batch():
    """API endpoint to classify multiple queries"""
    try:
        data = request.get_json()
        queries = data.get('queries', [])
        
        if not queries:
            return jsonify({'error': 'No queries provided'}), 400
        
        # Process batch
        pipeline = get_pipeline()
        tickets = pipeline.process_batch(queries)
        
        return jsonify({
            'success': True,
            'tickets': tickets,
            'count': len(tickets)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get pipeline statistics"""
    try:
        pipeline = get_pipeline()
        stats = pipeline.get_statistics()
        
        return jsonify({
            'success': True,
            'statistics': stats
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/tickets/priority/<priority>', methods=['GET'])
def get_tickets_by_priority(priority):
    """Get tickets by priority"""
    try:
        pipeline = get_pipeline()
        tickets = pipeline.get_tickets_by_priority(priority)
        
        return jsonify({
            'success': True,
            'tickets': tickets,
            'count': len(tickets)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/tickets/review', methods=['GET'])
def get_tickets_needing_review():
    """Get tickets needing human review"""
    try:
        pipeline = get_pipeline()
        tickets = pipeline.get_tickets_needing_review()
        
        return jsonify({
            'success': True,
            'tickets': tickets,
            'count': len(tickets)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': pipeline is not None
    })


if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("Starting Customer Support Automation Web App...")
    print("Access the application at: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
