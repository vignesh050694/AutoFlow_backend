"""
Intent Classifier Service

Analyzes form context (URL, field names, labels) to detect form intent
and provide contextual keywords for enhanced RAG queries.
"""

from typing import List, Tuple
from enum import Enum


class FormIntent(str, Enum):
    """Enumeration of supported form intent types"""
    JOB_APPLICATION = "job_application"
    CONTACT_FORM = "contact_form"
    REGISTRATION = "registration"
    PROFILE_UPDATE = "profile_update"
    GENERAL = "general"


class IntentClassifierService:
    """
    Service for classifying form intent based on URL patterns and field metadata.
    
    Uses keyword matching with weighted scoring to determine the most likely
    form purpose and provide contextual keywords for RAG query enhancement.
    """
    
    def __init__(self):
        """Initialize intent patterns with keywords and weights"""
        self.intent_patterns = {
            FormIntent.JOB_APPLICATION: {
                "url_keywords": [
                    "career", "careers", "job", "jobs", "apply", "application", 
                    "hiring", "recruit", "recruitment", "employment", "vacancy", 
                    "vacancies", "position", "opening"
                ],
                "field_keywords": [
                    "resume", "cv", "experience", "position", "salary", 
                    "employment", "skills", "education", "qualification",
                    "degree", "university", "college", "work", "employer",
                    "references", "cover", "letter", "portfolio"
                ],
                "weight": 1.0
            },
            FormIntent.CONTACT_FORM: {
                "url_keywords": [
                    "contact", "support", "help", "inquiry", "inquiries",
                    "feedback", "reach", "touch"
                ],
                "field_keywords": [
                    "message", "subject", "inquiry", "question", "comment",
                    "feedback", "reason", "topic", "issue", "concern"
                ],
                "weight": 0.8
            },
            FormIntent.REGISTRATION: {
                "url_keywords": [
                    "register", "signup", "sign-up", "sign_up", "create-account",
                    "create_account", "join", "new-account", "new_account",
                    "onboard", "onboarding"
                ],
                "field_keywords": [
                    "username", "password", "confirm", "terms", "agree",
                    "accept", "policy", "privacy", "account", "create"
                ],
                "weight": 0.9
            },
            FormIntent.PROFILE_UPDATE: {
                "url_keywords": [
                    "profile", "account", "settings", "preferences", "edit",
                    "update", "manage", "dashboard", "my-account", "my_account"
                ],
                "field_keywords": [
                    "bio", "about", "preferences", "notification", "privacy",
                    "avatar", "photo", "picture", "description", "interests"
                ],
                "weight": 0.7
            }
        }
    
    def classify_form(
        self, 
        url: str, 
        fields: List[dict]
    ) -> Tuple[FormIntent, float]:
        """
        Classify form intent based on URL and field metadata.
        
        Args:
            url: The page URL where the form is located
            fields: List of form field dictionaries with name, label, placeholder, type
        
        Returns:
            Tuple of (FormIntent, confidence_score) where confidence is 0.0-1.0
        
        Requirements: 4.1, 4.2, 4.3, 4.4, 4.5
        """
        scores = {}
        
        # Normalize URL for matching
        url_lower = url.lower()
        
        # Score each intent pattern
        for intent, patterns in self.intent_patterns.items():
            # Count URL keyword matches (weighted higher)
            url_score = sum(
                1 for keyword in patterns["url_keywords"] 
                if keyword in url_lower
            )
            
            # Build combined field text from all field metadata
            field_text_parts = []
            for field in fields:
                # Extract field metadata safely
                name = field.get("name", "") or ""
                label = field.get("label", "") or ""
                placeholder = field.get("placeholder", "") or ""
                
                field_text_parts.extend([
                    name.lower(),
                    label.lower(),
                    placeholder.lower()
                ])
            
            field_text = " ".join(field_text_parts)
            
            # Count field keyword matches
            field_score = sum(
                1 for keyword in patterns["field_keywords"] 
                if keyword in field_text
            )
            
            # Calculate weighted total score
            # URL matches are weighted 2x more than field matches
            total_score = (url_score * 2 + field_score) * patterns["weight"]
            scores[intent] = total_score
        
        # Determine best intent
        if not scores or max(scores.values()) == 0:
            # No matches found, default to GENERAL
            return FormIntent.GENERAL, 0.5
        
        # Get intent with highest score
        best_intent = max(scores, key=scores.get)
        max_score = scores[best_intent]
        
        # Normalize confidence to 0-1 range
        # Divide by 10 as a reasonable normalization factor
        # (assumes ~5 matches would give high confidence)
        confidence = min(max_score / 10.0, 1.0)
        
        # Ensure minimum confidence of 0.3 for detected intents
        if confidence < 0.3:
            confidence = 0.3
        
        return best_intent, confidence
    
    def get_context_keywords(self, intent: FormIntent) -> List[str]:
        """
        Get contextual keywords to enhance RAG query based on detected intent.
        
        These keywords are prepended to the search query to help retrieve
        more relevant information from the user's profile documents.
        
        Args:
            intent: The detected form intent
        
        Returns:
            List of contextual keywords for the intent
        
        Requirements: 5.1, 5.2, 5.3
        """
        context_map = {
            FormIntent.JOB_APPLICATION: [
                "professional experience",
                "work history",
                "skills",
                "education",
                "qualifications",
                "achievements",
                "career"
            ],
            FormIntent.CONTACT_FORM: [
                "contact information",
                "email",
                "phone",
                "address",
                "contact details"
            ],
            FormIntent.REGISTRATION: [
                "personal information",
                "basic details",
                "account information",
                "user details"
            ],
            FormIntent.PROFILE_UPDATE: [
                "profile information",
                "preferences",
                "bio",
                "about me",
                "personal details"
            ],
            FormIntent.GENERAL: []
        }
        
        return context_map.get(intent, [])
