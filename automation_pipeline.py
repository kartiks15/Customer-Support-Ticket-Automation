"""
Customer Support Ticket Automation Pipeline
Complete end-to-end pipeline for query classification and response generation
"""

from classifier import SupportTicketClassifier
from response_generator import ResponseGenerator
import json
from datetime import datetime


class TicketAutomationPipeline:
    """Complete automation pipeline for customer support tickets"""
    
    def __init__(self, model_path='models/best_model', label_mapping_path='models/label_mapping.json'):
        print("Initializing Customer Support Automation Pipeline...")
        
        # Initialize components
        self.classifier = SupportTicketClassifier(model_path, label_mapping_path)
        self.response_generator = ResponseGenerator()
        
        # Ticket tracking
        self.ticket_history = []
        
        print("Pipeline ready!")
    
    def process_query(self, query, user_id=None, return_details=False):
        """
        Process a customer support query end-to-end
        
        Args:
            query: Customer query string
            user_id: Optional user identifier
            return_details: If True, return detailed classification info
            
        Returns:
            Dictionary with complete ticket information
        """
        # Classify query
        classification = self.classifier.predict(
            query,
            return_probabilities=return_details,
            top_k=3
        )
        
        # Generate response
        response = self.response_generator.generate_response(
            category=classification['predicted_category'],
            confidence=classification['confidence'],
            query=query
        )
        
        # Create ticket
        ticket = {
            "ticket_id": self._generate_ticket_id(),
            "timestamp": datetime.now().isoformat(),
            "user_id": user_id,
            "query": query,
            "classification": {
                "category": classification['predicted_category'],
                "confidence": classification['confidence'],
                "label": classification['label']
            },
            "response": response['response'],
            "actions": response['actions'],
            "priority": response['priority']
        }
        
        # Add detailed predictions if requested
        if return_details and 'top_predictions' in classification:
            ticket["alternative_categories"] = classification['top_predictions'][1:]
        
        # Add warning if low confidence
        if classification['confidence'] < 0.7:
            ticket["needs_human_review"] = True
            ticket["warning"] = "Low confidence - manual review recommended"
        else:
            ticket["needs_human_review"] = False
        
        # Track ticket
        self.ticket_history.append(ticket)
        
        return ticket
    
    def process_batch(self, queries, user_ids=None):
        """
        Process multiple queries in batch
        
        Args:
            queries: List of query strings
            user_ids: Optional list of user identifiers
            
        Returns:
            List of ticket dictionaries
        """
        if user_ids is None:
            user_ids = [None] * len(queries)
        
        tickets = []
        for query, user_id in zip(queries, user_ids):
            ticket = self.process_query(query, user_id)
            tickets.append(ticket)
        
        return tickets
    
    def get_ticket_by_id(self, ticket_id):
        """Retrieve ticket by ID"""
        for ticket in self.ticket_history:
            if ticket['ticket_id'] == ticket_id:
                return ticket
        return None
    
    def get_tickets_by_priority(self, priority):
        """Get all tickets with specific priority"""
        return [t for t in self.ticket_history if t['priority'] == priority]
    
    def get_tickets_needing_review(self):
        """Get all tickets flagged for human review"""
        return [t for t in self.ticket_history if t.get('needs_human_review', False)]
    
    def export_tickets(self, filepath='tickets_export.json'):
        """Export all tickets to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.ticket_history, f, indent=2)
        print(f"Exported {len(self.ticket_history)} tickets to {filepath}")
    
    def get_statistics(self):
        """Get pipeline statistics"""
        if not self.ticket_history:
            return {"message": "No tickets processed yet"}
        
        total = len(self.ticket_history)
        priorities = {}
        categories = {}
        needs_review = 0
        
        for ticket in self.ticket_history:
            # Count priorities
            priority = ticket['priority']
            priorities[priority] = priorities.get(priority, 0) + 1
            
            # Count categories
            category = ticket['classification']['category']
            categories[category] = categories.get(category, 0) + 1
            
            # Count review flags
            if ticket.get('needs_human_review', False):
                needs_review += 1
        
        avg_confidence = sum(t['classification']['confidence'] for t in self.ticket_history) / total
        
        return {
            "total_tickets": total,
            "average_confidence": avg_confidence,
            "needs_human_review": needs_review,
            "review_percentage": (needs_review / total) * 100,
            "priority_distribution": priorities,
            "top_categories": dict(sorted(categories.items(), key=lambda x: x[1], reverse=True)[:10])
        }
    
    def _generate_ticket_id(self):
        """Generate unique ticket ID"""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        count = len(self.ticket_history) + 1
        return f"TKT-{timestamp}-{count:04d}"
    
    def format_ticket_response(self, ticket):
        """Format ticket for display"""
        output = f"\n{'='*80}\n"
        output += f"TICKET ID: {ticket['ticket_id']}\n"
        output += f"Priority: {ticket['priority'].upper()}\n"
        output += f"Category: {ticket['classification']['category']}\n"
        output += f"Confidence: {ticket['classification']['confidence']:.2%}\n"
        output += f"{'='*80}\n\n"
        
        output += f"QUERY:\n{ticket['query']}\n\n"
        
        output += f"RESPONSE:\n{ticket['response']}\n\n"
        
        if ticket['actions']:
            output += "RECOMMENDED ACTIONS:\n"
            for i, action in enumerate(ticket['actions'], 1):
                output += f"  {i}. {action}\n"
        
        if ticket.get('needs_human_review'):
            output += f"\n⚠️  {ticket['warning']}\n"
        
        output += f"\n{'='*80}\n"
        
        return output


def main():
    """Demo of the automation pipeline"""
    # Initialize pipeline
    pipeline = TicketAutomationPipeline()
    
    # Test queries
    test_queries = [
        "I haven't received my card yet and it's been 2 weeks",
        "My card was stolen, what should I do?",
        "How can I change my PIN?",
        "There's a payment I don't recognize on my account",
        "I want to link my card to the app",
        "My card payment was declined at the store",
        "How do I activate my new card?",
        "I need to transfer money but it's not working"
    ]
    
    print("\n" + "="*80)
    print("CUSTOMER SUPPORT TICKET AUTOMATION PIPELINE - DEMO")
    print("="*80)
    
    # Process queries
    for i, query in enumerate(test_queries, 1):
        print(f"\n[Processing Query {i}/{len(test_queries)}]")
        ticket = pipeline.process_query(query, user_id=f"USER{i:03d}", return_details=True)
        print(pipeline.format_ticket_response(ticket))
    
    # Show statistics
    print("\n" + "="*80)
    print("PIPELINE STATISTICS")
    print("="*80)
    stats = pipeline.get_statistics()
    print(json.dumps(stats, indent=2))
    
    # Export tickets
    pipeline.export_tickets('demo_tickets.json')
    print("\n✓ Demo complete! Tickets exported to demo_tickets.json")


if __name__ == "__main__":
    main()
