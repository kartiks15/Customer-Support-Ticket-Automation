"""
Response Generator
Generates appropriate responses based on classified query categories
"""

import json
import os


class ResponseGenerator:
    """Generate contextual responses based on query classification"""
    
    def __init__(self, responses_path='responses.json'):
        self.responses_path = responses_path
        self.responses = self.load_responses()
    
    def load_responses(self):
        """Load predefined responses for each category"""
        if os.path.exists(self.responses_path):
            with open(self.responses_path, 'r') as f:
                return json.load(f)
        else:
            # Create default responses if file doesn't exist
            return self.create_default_responses()
    
    def create_default_responses(self):
        """Create default responses for Banking77 categories"""
        responses = {
            "card_arrival": {
                "response": "I understand you're inquiring about your card delivery. Your card typically arrives within 5-7 business days. You can track your card delivery in the app under 'Card Status'. If it's been more than 2 weeks, please contact our support team for assistance.",
                "actions": ["Check card status in app", "Contact support if delayed"],
                "priority": "medium"
            },
            "card_linking": {
                "response": "To link your card to the app: 1) Open the app and go to 'Cards' section, 2) Tap 'Link Existing Card', 3) Enter your card details, 4) Verify with the code sent to your phone. If you found a previously lost card, you can reactivate it through the same process.",
                "actions": ["Open app Cards section", "Select Link Existing Card", "Enter card details"],
                "priority": "low"
            },
            "activate_my_card": {
                "response": "To activate your new card: 1) Open the app and go to 'Cards', 2) Select your new card, 3) Tap 'Activate Card', 4) Set up your PIN. You can start using your card immediately after activation.",
                "actions": ["Open app", "Go to Cards", "Activate and set PIN"],
                "priority": "medium"
            },
            "card_payment_not_recognised": {
                "response": "I see there's an unrecognized payment on your account. Please check your recent transactions in the app. If you don't recognize this payment, you can dispute it directly through the app or contact our fraud team immediately.",
                "actions": ["Review transaction details", "Dispute payment if fraudulent", "Contact fraud team"],
                "priority": "high"
            },
            "lost_or_stolen_card": {
                "response": "I'm sorry to hear about your lost or stolen card. Please freeze your card immediately through the app to prevent unauthorized use. Then, order a replacement card from the 'Cards' section. Your new card will arrive in 5-7 business days.",
                "actions": ["FREEZE CARD IMMEDIATELY", "Order replacement card", "Monitor account for suspicious activity"],
                "priority": "high"
            },
            "pin_blocked": {
                "response": "Your PIN appears to be blocked after multiple incorrect attempts. You can reset your PIN through the app: Go to Cards > Select your card > Reset PIN. You'll need to verify your identity first.",
                "actions": ["Open app", "Go to Cards", "Reset PIN with verification"],
                "priority": "medium"
            },
            "change_pin": {
                "response": "To change your PIN: 1) Open the app and go to 'Cards', 2) Select your card, 3) Tap 'Change PIN', 4) Enter your current PIN, 5) Enter and confirm your new PIN. Your PIN will be updated immediately.",
                "actions": ["Open app Cards section", "Select Change PIN", "Enter old and new PIN"],
                "priority": "low"
            },
            "declined_card_payment": {
                "response": "Your card payment was declined. Common reasons include: insufficient funds, incorrect card details, spending limit exceeded, or card restrictions. Please check your balance and card status in the app. If the issue persists, contact support.",
                "actions": ["Check account balance", "Verify card is active", "Review spending limits"],
                "priority": "medium"
            },
            "transfer_not_received_by_recipient": {
                "response": "I understand the transfer hasn't been received yet. Transfer times vary: Internal transfers are instant, while external transfers can take 1-3 business days. Please verify the recipient's details and check the transaction status in your app.",
                "actions": ["Check transaction status", "Verify recipient details", "Wait for processing time"],
                "priority": "medium"
            },
            "balance_not_updated_after_bank_transfer": {
                "response": "Bank transfers can take 1-3 business days to reflect in your balance. If it's been longer, please check the transaction status in the app. You may need to contact your sending bank to verify the transfer was processed.",
                "actions": ["Check transaction history", "Wait for processing period", "Verify with sending bank"],
                "priority": "medium"
            },
            "card_not_working": {
                "response": "I'm sorry your card isn't working. Please try: 1) Check if your card is activated, 2) Verify your PIN is correct, 3) Ensure sufficient balance, 4) Check if contactless is enabled. If none of these work, your card may be damaged and need replacement.",
                "actions": ["Verify card activation", "Check balance", "Try different payment method", "Order replacement if damaged"],
                "priority": "high"
            },
            "top_up_failed": {
                "response": "Your top-up failed. This could be due to: insufficient funds in the source account, incorrect card details, or transaction limits. Please verify your payment method details and try again. Check your limits in the app settings.",
                "actions": ["Verify payment method", "Check transaction limits", "Try alternative top-up method"],
                "priority": "medium"
            },
            "request_refund": {
                "response": "To request a refund: 1) Find the transaction in your transaction history, 2) Tap on the transaction, 3) Select 'Request Refund', 4) Provide reason and details. Refunds typically process in 5-10 business days depending on the merchant.",
                "actions": ["Locate transaction", "Submit refund request", "Wait for processing"],
                "priority": "medium"
            },
            "get_physical_card": {
                "response": "To order a physical card: 1) Open the app and go to 'Cards', 2) Tap 'Order Physical Card', 3) Confirm your delivery address, 4) Complete the order. Your card will arrive in 5-7 business days. There may be a small fee for card issuance.",
                "actions": ["Open app", "Order physical card", "Confirm address"],
                "priority": "low"
            },
            "verify_my_identity": {
                "response": "To verify your identity: 1) Open the app and go to Settings > Identity Verification, 2) Upload a valid government ID, 3) Take a selfie for facial verification, 4) Provide any additional requested documents. Verification usually completes within 24 hours.",
                "actions": ["Go to Identity Verification", "Upload documents", "Complete facial verification"],
                "priority": "high"
            },
            "default": {
                "response": "Thank you for contacting support. I've noted your query and our team will assist you shortly. Please check your email for updates, or you can track your ticket status in the app under 'Support'.",
                "actions": ["Check email for updates", "Monitor ticket in app"],
                "priority": "medium"
            }
        }
        
        # Save default responses
        with open(self.responses_path, 'w') as f:
            json.dump(responses, f, indent=2)
        
        return responses
    
    def generate_response(self, category, confidence=None, query=None):
        """
        Generate response based on classification
        
        Args:
            category: Classified category
            confidence: Confidence score of classification
            query: Original user query
            
        Returns:
            Dictionary with response details
        """
        # Get response template
        response_template = self.responses.get(
            category,
            self.responses.get("default")
        )
        
        # Build complete response
        response = {
            "category": category,
            "response": response_template["response"],
            "actions": response_template["actions"],
            "priority": response_template["priority"],
            "confidence": confidence
        }
        
        # Add warnings for low confidence
        if confidence and confidence < 0.7:
            response["warning"] = "Low confidence classification. Response may not be accurate."
            response["suggestion"] = "Please provide more details or contact support directly."
        
        # Add query if provided
        if query:
            response["original_query"] = query
        
        return response
    
    def format_response_text(self, response_dict):
        """Format response dictionary into readable text"""
        text = f"**Category**: {response_dict['category']}\n\n"
        text += f"{response_dict['response']}\n\n"
        
        if response_dict['actions']:
            text += "**Next Steps**:\n"
            for i, action in enumerate(response_dict['actions'], 1):
                text += f"{i}. {action}\n"
        
        if 'warning' in response_dict:
            text += f"\n⚠️ {response_dict['warning']}\n"
            text += f"💡 {response_dict['suggestion']}\n"
        
        if response_dict['confidence']:
            text += f"\n*Confidence: {response_dict['confidence']:.2%}*"
        
        return text


if __name__ == "__main__":
    # Test response generator
    generator = ResponseGenerator()
    
    test_categories = [
        ("card_arrival", 0.95),
        ("lost_or_stolen_card", 0.98),
        ("change_pin", 0.85),
        ("unknown_category", 0.45)
    ]
    
    print("=== Testing Response Generator ===\n")
    
    for category, confidence in test_categories:
        response = generator.generate_response(category, confidence)
        formatted = generator.format_response_text(response)
        
        print(formatted)
        print("=" * 80)
        print()
