import re
import numpy as np
from typing import List, Dict, Any, Tuple

torch = None
pipeline = None
AutoModelForSequenceClassification = None
AutoTokenizer = None
SentenceTransformer = None

try:
    from huggingface_hub import try_to_load_from_cache
except ImportError:
    try_to_load_from_cache = None

INTENT_CATEGORIES = [
    "Account Closure",
    "Payment Issue",
    "Complaint",
    "Fraud Concern",
    "Loan Query",
    "Product Inquiry",
    "Other"
]
SENTIMENT_MODEL_NAME = "ProsusAI/finbert"
ZERO_SHOT_MODEL_NAME = "MoritzLaurer/ModernBERT-large-zeroshot-v2.0"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CALL_TYPES = [
    "customer_bank",
    "credit_solutions",
    "customer_service",
    "allegro",
    "client_services",
    "collections_call",
    "commercial",
    "complaint_operations",
    "customer_solutions",
    "fraud",
    "installment"
]

INTENT_KEYWORDS = {
    "Account Closure": [
        "close", "closure", "cancel", "terminate", "annual fee", "don't use",
        "not use", "no longer", "switch", "other card", "cashback"
    ],
    "Payment Issue": [
        "payment", "failed", "declined", "pending", "delay", "transaction",
        "charge", "billing", "paid"
    ],
    "Complaint": [
        "complaint", "issue", "problem", "unhappy", "unsatisfied", "manager",
        "poor service", "bad service"
    ],
    "Fraud Concern": [
        "fraud", "unauthorized", "suspicious", "scam", "stolen", "hacked"
    ],
    "Loan Query": [
        "loan", "interest", "approval", "emi", "mortgage", "credit"
    ],
    "Product Inquiry": [
        "product", "card", "offer", "cashback", "reward", "feature", "limit"
    ],
}

INTENT_EXAMPLES = {
    "Account Closure": [
        "I want to close my account",
        "Please cancel my credit card",
        "I no longer use this card",
        "The annual fee is too high and I want to terminate the card",
        "I switched to another provider and want to deactivate this account",
    ],
    "Payment Issue": [
        "My payment failed",
        "The transaction was declined",
        "My payment is still pending",
        "I was charged incorrectly",
        "The bill shows a late fee or duplicate payment",
    ],
    "Complaint": [
        "I am unhappy with the service",
        "I want to raise a complaint",
        "My issue has not been resolved",
        "The agent was rude and I need a manager",
        "I had a poor customer service experience",
    ],
    "Fraud Concern": [
        "There is an unauthorized transaction on my card",
        "My card was stolen",
        "I see suspicious account activity",
        "I think my account was hacked",
        "I received a phishing or scam message",
    ],
    "Loan Query": [
        "I want to know my loan approval status",
        "What is the interest rate for my loan",
        "I have a question about EMI",
        "I need information about mortgage payments",
        "Can you explain my credit loan options",
    ],
    "Product Inquiry": [
        "I want to know about card offers",
        "What rewards are available on this product",
        "Can you explain cashback benefits",
        "I want to increase my credit limit",
        "Tell me about this card feature",
    ],
}

ROOT_CAUSE_EXAMPLES = {
    "Fraud Concern": {
        "Unauthorized Transaction": [
            "I did not authorize this transaction",
            "There is an unknown charge on my account",
            "Someone used my card without permission",
        ],
        "Suspicious Account Activity": [
            "I see suspicious activity on my account",
            "There are unusual transactions in my statement",
            "My account activity looks abnormal",
        ],
        "Stolen Card Concern": [
            "My card was stolen",
            "I lost my card and someone may be using it",
            "My wallet was stolen with my card",
        ],
        "Phishing Concern": [
            "I received a phishing message",
            "Someone asked for my OTP or password",
            "I got a scam call about my bank account",
        ],
    },
    "Payment Issue": {
        "Failed Payment Transaction": [
            "My payment failed",
            "The payment did not go through",
            "The transaction failed while paying",
        ],
        "Payment Declined": [
            "My card was declined",
            "The transaction was rejected",
            "The merchant says payment declined",
        ],
        "Pending Transaction": [
            "My payment is pending",
            "The transaction is still processing",
            "The amount is stuck as pending",
        ],
        "Incorrect Charge": [
            "I was charged the wrong amount",
            "There is a duplicate charge",
            "I was overcharged on my bill",
        ],
        "Refund Request": [
            "I need a refund",
            "The refund has not arrived",
            "Please reverse this transaction",
        ],
    },
    "Complaint": {
        "Service Quality Concern": [
            "I am unhappy with customer service",
            "The service quality was poor",
            "My issue was not handled properly",
        ],
        "Agent Behavior Concern": [
            "The agent was rude",
            "The representative was not helpful",
            "The support person behaved badly",
        ],
        "Escalation Request": [
            "I want to speak to a manager",
            "Please escalate this issue",
            "I need senior support for this complaint",
        ],
        "Unresolved Issue": [
            "My issue is still not resolved",
            "I have called multiple times for the same problem",
            "No one fixed my problem yet",
        ],
    },
    "Loan Query": {
        "Loan Information Request": [
            "I need information about a loan",
            "Please explain my loan options",
            "I have questions about taking a loan",
        ],
        "Interest Rate Query": [
            "What is the interest rate",
            "How much interest will I pay",
            "Please explain the loan interest",
        ],
        "Loan Approval Status": [
            "Is my loan approved",
            "I want to check approval status",
            "My loan application is pending approval",
        ],
        "EMI Query": [
            "What is my EMI amount",
            "I need help with monthly installments",
            "Can you explain my repayment schedule",
        ],
    },
    "Account Closure": {
        "High Annual Fee": [
            "The annual fee is too high",
            "I want to close because of card fees",
            "The fee is not worth it",
        ],
        "Better Competitor Offer": [
            "Another card has better cashback",
            "I found a better offer elsewhere",
            "A competitor gives better rewards",
        ],
        "Switched To Another Provider": [
            "I switched to another provider",
            "I am moving to another bank",
            "I no longer want to use this card",
        ],
        "Account Closure Request": [
            "I want to close my account",
            "Please cancel my card",
            "Deactivate this account",
        ],
    },
    "Product Inquiry": {
        "Card Feature Query": [
            "Tell me about this card feature",
            "What features are included",
            "How does this card work",
        ],
        "Rewards Query": [
            "What rewards are available",
            "How do reward points work",
            "Tell me about cashback benefits",
        ],
        "Limit Query": [
            "Can I increase my credit limit",
            "What is my card limit",
            "I want a higher spending limit",
        ],
        "Offer Inquiry": [
            "What offers are available",
            "Do I have any card offer",
            "Tell me about current promotions",
        ],
    },
}

class CallAnalyzer:

    def __init__(
        self,
        load_models: bool = False,
        use_semantic_intent: bool = True,
        use_model_sentiment: bool = True,
        use_semantic_root_cause: bool = True,
        local_files_only: bool = True
    ):

        self.device = -1
        self.load_models = load_models
        self.use_semantic_intent = use_semantic_intent
        self.use_model_sentiment = use_model_sentiment
        self.use_semantic_root_cause = use_semantic_root_cause
        self.local_files_only = local_files_only
        self.intent_classifier = None
        self.sentiment_pipeline = None
        self.embedding_model = None
        self.intent_example_embeddings = None
        self.intent_example_labels = []
        self.root_cause_embeddings = {}
        self.root_cause_labels = {}
        self.semantic_intent_failed = False
        self.model_sentiment_failed = False
        self.semantic_root_cause_failed = False

        if not load_models:
            return

        print("[INIT] Loading Zero-Shot Classifier...")
        self._ensure_transformers()
        self.device = self._get_device()

        self.intent_classifier = pipeline(
            "zero-shot-classification",
            model=ZERO_SHOT_MODEL_NAME,
            model_kwargs={"local_files_only": self.local_files_only},
            device=self.device
        )

        print("[INIT] Loading Sentiment Model...")

        self._ensure_sentiment_pipeline()

        print("[INIT] Loading Embedding Model...")
        self._ensure_sentence_transformer_library()

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            local_files_only=self.local_files_only
        )

        print("[INIT] Models Loaded Successfully")

    def _get_device(self):
        global torch

        if torch is None:
            try:
                import torch as torch_module
                torch = torch_module
            except ImportError:
                return -1

        return 0 if torch.cuda.is_available() else -1

    def _ensure_transformers(self):
        global AutoModelForSequenceClassification
        global AutoTokenizer
        global pipeline

        if (
            pipeline is not None
            and AutoTokenizer is not None
            and AutoModelForSequenceClassification is not None
        ):
            return

        try:
            from transformers import (
                AutoModelForSequenceClassification as model_class,
                AutoTokenizer as tokenizer_class,
                pipeline as pipeline_factory
            )
        except ImportError:
            raise RuntimeError("transformers is not installed")

        AutoModelForSequenceClassification = model_class
        AutoTokenizer = tokenizer_class
        pipeline = pipeline_factory

    def _ensure_sentence_transformer_library(self):
        global SentenceTransformer

        if SentenceTransformer is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer as model_class
        except ImportError:
            raise RuntimeError("sentence-transformers is not installed")

        SentenceTransformer = model_class

    def _ensure_intent_classifier(self):
        self._ensure_transformers()
        self.device = self._get_device()
        if self.intent_classifier is None:
            self.intent_classifier = pipeline(
                "zero-shot-classification",
                model=ZERO_SHOT_MODEL_NAME,
                model_kwargs={"local_files_only": self.local_files_only},
                device=self.device
            )

    def _ensure_sentiment_pipeline(self):
        if not self._is_hf_model_cached(SENTIMENT_MODEL_NAME):
            raise RuntimeError(f"{SENTIMENT_MODEL_NAME} is not cached locally")
        self._ensure_transformers()
        self.device = self._get_device()
        if self.sentiment_pipeline is None:
            tokenizer = AutoTokenizer.from_pretrained(
                SENTIMENT_MODEL_NAME,
                local_files_only=self.local_files_only
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                SENTIMENT_MODEL_NAME,
                local_files_only=self.local_files_only
            )
            self.sentiment_pipeline = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                device=self.device
            )

    def _ensure_embedding_model(self):
        self._ensure_sentence_transformer_library()
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(
                EMBEDDING_MODEL_NAME,
                local_files_only=self.local_files_only
            )

    def _ensure_intent_examples(self):
        self._ensure_embedding_model()

        if self.intent_example_embeddings is not None:
            return

        examples = []
        labels = []

        for category, category_examples in INTENT_EXAMPLES.items():
            for example in category_examples:
                examples.append(example)
                labels.append(category)

        embeddings = self.embedding_model.encode(
            examples,
            batch_size=32,
            show_progress_bar=False
        )

        self.intent_example_embeddings = np.asarray(embeddings)
        self.intent_example_labels = labels

    def _ensure_root_cause_examples(self, intent: str):
        self._ensure_embedding_model()

        if intent in self.root_cause_embeddings:
            return

        examples = []
        labels = []

        root_cause_map = ROOT_CAUSE_EXAMPLES.get(intent, {})

        for root_cause, root_cause_examples in root_cause_map.items():
            for example in root_cause_examples:
                examples.append(example)
                labels.append(root_cause)

        if not examples:
            self.root_cause_embeddings[intent] = None
            self.root_cause_labels[intent] = []
            return

        embeddings = self.embedding_model.encode(
            examples,
            batch_size=32,
            show_progress_bar=False
        )

        self.root_cause_embeddings[intent] = np.asarray(embeddings)
        self.root_cause_labels[intent] = labels

    @staticmethod
    def _cosine_similarity(vector, matrix):
        vector = np.asarray(vector)
        matrix = np.asarray(matrix)

        vector_norm = np.linalg.norm(vector)
        matrix_norm = np.linalg.norm(matrix, axis=1)
        denominator = np.maximum(vector_norm * matrix_norm, 1e-12)

        return np.dot(matrix, vector) / denominator

    def _is_hf_model_cached(self, model_name: str) -> bool:
        if not self.local_files_only:
            return True

        if try_to_load_from_cache is None:
            return False

        has_config = (
            try_to_load_from_cache(model_name, "config.json") is not None
        )
        has_weights = any(
            try_to_load_from_cache(model_name, filename) is not None
            for filename in ["model.safetensors", "pytorch_model.bin"]
        )

        return has_config and has_weights

    # ---------------------------------------------------
# Intent Classification
# ---------------------------------------------------

    def classify_intent(self, transcript: str):

        try:
            if self.use_semantic_intent:
                semantic_result = self.classify_intent_semantic(transcript)
                if semantic_result is not None:
                    return semantic_result

            if not self.load_models:
                return self.classify_intent_fast(transcript)

            self._ensure_intent_classifier()

            result = self.intent_classifier(
                transcript[:1000],
                INTENT_CATEGORIES
            )

            return (
                result["labels"][0],
                float(result["scores"][0])
            )

        except Exception as e:

            print(f"Intent Error: {e}")

            return "Other", 0.50

    def classify_intent_semantic(self, transcript: str):
        if self.semantic_intent_failed:
            return None

        try:
            self._ensure_intent_examples()

            text = transcript[:1200]
            transcript_embedding = self.embedding_model.encode(text)
            similarities = self._cosine_similarity(
                transcript_embedding,
                self.intent_example_embeddings
            )

            category_scores = {}

            for label in INTENT_EXAMPLES:
                label_scores = [
                    score
                    for score, score_label in zip(
                        similarities,
                        self.intent_example_labels
                    )
                    if score_label == label
                ]

                if label_scores:
                    category_scores[label] = float(max(label_scores))

            if not category_scores:
                return None

            ranked = sorted(
                category_scores.items(),
                key=lambda item: item[1],
                reverse=True
            )
            category, best_score = ranked[0]
            second_score = ranked[1][1] if len(ranked) > 1 else 0.0
            margin = best_score - second_score

            if best_score < 0.30:
                return "Other", 0.58

            confidence = min(
                0.94,
                max(0.62, 0.58 + best_score * 0.35 + margin * 0.35)
            )

            return category, confidence

        except Exception as e:
            print(f"Semantic Intent Fallback: {e}")
            self.semantic_intent_failed = True
            return None

    def classify_intent_fast(self, transcript: str):
        text = transcript.lower()
        scores = {}

        for category, keywords in INTENT_KEYWORDS.items():
            score = sum(1 for keyword in keywords if keyword in text)
            if score:
                scores[category] = score

        if not scores:
            return "Other", 0.60

        category, hits = max(scores.items(), key=lambda item: item[1])
        confidence = min(0.95, 0.68 + (hits * 0.08))
        return category, confidence
    
    # ---------------------------------------------------
    # call type Classification
    # ---------------------------------------------------

    def classify_call_type(self, transcript):

        text = transcript.lower()

        if "fraud" in text:
            return "fraud", 0.95

        elif "installment" in text:
            return "installment", 0.95

        elif "collection" in text:
            return "collections_call", 0.95

        elif "complaint" in text:
            return "complaint_operations", 0.95

        elif "loan" in text:
            return "credit_solutions", 0.90

        return "customer_service", 0.80

    # ---------------------------------------------------
    # Sentiment Analysis
    # ---------------------------------------------------

    def analyze_sentiment(self, transcript: str):

        try:
            if not self.use_model_sentiment or self.model_sentiment_failed:
                return self.analyze_sentiment_fast(transcript)

            self._ensure_sentiment_pipeline()

            result = self.sentiment_pipeline(
                transcript[:512]
            )[0]

            label = result["label"].lower()

            mapping = {
                "positive": "Positive",
                "negative": "Negative",
                "neutral": "Neutral"
            }

            return (
                mapping.get(label, "Neutral"),
                float(result["score"])
            )

        except Exception as e:

            print(f"Model Sentiment Fallback: {e}")
            self.model_sentiment_failed = True

            return self.analyze_sentiment_fast(transcript)

    def analyze_sentiment_fast(self, transcript: str):
        text = transcript.lower()

        negative_words = [
            "angry", "bad", "cancel", "complaint", "declined", "delay",
            "failed", "fraud", "issue", "problem", "stolen", "unhappy",
            "unauthorized", "wrong", "rude", "escalate", "overcharged",
            "late fee", "blocked", "phishing", "dispute"
        ]
        positive_words = [
            "appreciate", "great", "good", "helpful", "resolved", "thanks",
            "thank", "excellent", "satisfied"
        ]

        negative_score = sum(1 for word in negative_words if word in text)
        positive_score = sum(1 for word in positive_words if word in text)

        if negative_score > positive_score:
            return "Negative", min(0.95, 0.70 + negative_score * 0.05)
        if positive_score > negative_score:
            return "Positive", min(0.95, 0.70 + positive_score * 0.05)
        return "Neutral", 0.72

    # ---------------------------------------------------
    # Fast Summary
    # ---------------------------------------------------

    def generate_summary(self, transcript: str, intent: str = "General"):

     try:

        sentences = re.split(r"[.!?]", transcript)

        sentences = [
            s.strip()
            for s in sentences
            if len(s.split()) > 5
        ]

        if not sentences:
            return transcript[:250]

        summary = (
            f"Customer contacted support regarding {intent.lower()}. "
            + ". ".join(sentences[:2])
        )

        return summary[:400]

     except Exception:
        return transcript[:250]

    # ---------------------------------------------------
    # Fast Keywords
    # ---------------------------------------------------

    def extract_keywords(
        self,
        transcript: str,
        top_n: int = 5
    ):

        words = re.findall(
            r"\b[a-zA-Z]{4,}\b",
            transcript.lower()
        )

        stop_words = {
            "this","that","with","have","from",
            "your","their","about","there",
            "would","could","should","been",
            "were","they","them","because",
            "customer","account","payment"
        }

        words = [
            w for w in words
            if w not in stop_words
        ]

        from collections import Counter

        counts = Counter(words)

        return [
            w
            for w, _ in counts.most_common(top_n)
        ]

    # ---------------------------------------------------
    # Root Cause
    # ---------------------------------------------------

    def identify_root_cause(
        self,
        transcript: str,
        intent: str
    ):

        if self.use_semantic_root_cause and not self.semantic_root_cause_failed:
            semantic_root_cause = self.identify_root_cause_semantic(
                transcript,
                intent
            )
            if semantic_root_cause is not None:
                return semantic_root_cause

        text = transcript.lower()

        patterns = {

            "Fraud Concern": {
                "fraud": "Potential Fraud Activity",
                "unauthorized": "Unauthorized Transaction",
                "suspicious": "Suspicious Account Activity",
                "scam": "Scam Related Concern",
                "phishing": "Phishing Concern",
                "stolen": "Stolen Card Concern",
                "hacked": "Compromised Account Concern"
            },

            "Payment Issue": {
                "failed": "Failed Payment Transaction",
                "declined": "Payment Declined",
                "pending": "Pending Transaction",
                "delay": "Payment Processing Delay",
                "refund": "Refund Request",
                "overcharged": "Incorrect Charge",
                "late fee": "Late Fee Concern",
                "autopay": "Autopay Issue"
            },

            "Complaint": {
                "issue": "Customer Service Issue",
                "problem": "Customer Reported Problem",
                "complaint": "Formal Customer Complaint",
                "service": "Service Quality Concern",
                "rude": "Agent Behavior Concern",
                "escalate": "Escalation Request",
                "manager": "Escalation Request"
            },

            "Loan Query": {
                "loan": "Loan Information Request",
                "interest": "Interest Rate Query",
                "approval": "Loan Approval Status"
            },

            "Account Closure": {

    "annual fee":
        "High Annual Fee",

    "fee":
        "High Annual Fee",

    "cashback":
        "Better Competitor Offer",

    "other card":
        "Switched To Another Provider",

    "switch":
        "Switched To Another Provider",

    "close":
        "Account Closure Request",

    "closure":
        "Account Closure Request",

    "don't use":
        "Card Not Being Used",

    "not use":
        "Card Not Being Used",

    "no longer":
        "Card Not Needed"
}
        }

        if intent in patterns:

            for keyword, reason in patterns[intent].items():

                if keyword in text:
                    return reason

        return f"{intent} Related Query"

    def identify_root_cause_semantic(
        self,
        transcript: str,
        intent: str
    ):
        try:
            self._ensure_root_cause_examples(intent)

            vectors = self.root_cause_embeddings.get(intent)
            labels = self.root_cause_labels.get(intent, [])

            if vectors is None or not labels:
                return None

            transcript_embedding = self.embedding_model.encode(
                transcript[:1200]
            )
            similarities = self._cosine_similarity(
                transcript_embedding,
                vectors
            )

            ranked_index = int(np.argmax(similarities))
            best_score = float(similarities[ranked_index])

            if best_score < 0.28:
                return None

            return labels[ranked_index]

        except Exception as e:
            print(f"Semantic Root Cause Fallback: {e}")
            self.semantic_root_cause_failed = True
            return None

    # ---------------------------------------------------
    # Confidence
    # ---------------------------------------------------

    def calculate_confidence(
        self,
        intent_score,
        sentiment_score
    ):

        return round(
            ((intent_score * 0.6) +
             (sentiment_score * 0.4)) * 100,
            1
        )

    def requires_review(
        self,
        transcript: str,
        intent: str,
        confidence: float
    ) -> bool:
        text = transcript.lower()

        negative_markers = [
            "angry", "bad", "complaint", "declined", "delay", "failed",
            "fraud", "issue", "problem", "stolen", "unhappy",
            "unauthorized", "wrong", "rude", "dispute"
        ]
        positive_markers = [
            "appreciate", "great", "good", "helpful", "resolved",
            "thanks", "thank", "excellent", "satisfied"
        ]

        has_negative = any(word in text for word in negative_markers)
        has_positive = any(word in text for word in positive_markers)
        has_high_risk_signal = any(
            word in text
            for word in [
                "fraud", "unauthorized", "stolen", "hacked",
                "phishing", "scam", "suspicious"
            ]
        )

        return (
            confidence < 80
            or intent == "Other"
            or intent == "Fraud Concern"
            or has_high_risk_signal
            or len(text.split()) < 8
            or (has_negative and has_positive)
        )

    # ---------------------------------------------------
    # Main Analysis
    # ---------------------------------------------------

    def analyze_transcript(
        self,
        transcript: str
    ) -> Dict[str, Any]:

        intent, intent_conf = self.classify_intent(transcript)

        call_type, call_type_conf = self.classify_call_type(
            transcript
        )

        sentiment, sentiment_conf = self.analyze_sentiment(
            transcript
        )

        summary = self.generate_summary(
            transcript,
            intent
        )

        keywords = self.extract_keywords(transcript)

        root_cause = self.identify_root_cause(
            transcript,
            intent
        )

        confidence = self.calculate_confidence(
            intent_conf,
            sentiment_conf
        )

        review_required = self.requires_review(
            transcript,
            intent,
            confidence
        )

        return {
    "category": intent,
    "call_type": call_type,

    "root_cause": root_cause,

    "sentiment": sentiment,

    "summary": summary,

    "keywords": keywords,

    "confidence_score": confidence,

    "review_required": review_required,

    "intent_confidence":
        round(intent_conf * 100, 1),

    "call_type_confidence":
        round(call_type_conf * 100, 1),

    "sentiment_confidence":
        round(sentiment_conf * 100, 1)
}
    # ---------------------------------------------------
    # Embeddings
    # ---------------------------------------------------

    def get_embedding(self, text):

        self._ensure_embedding_model()
        return self.embedding_model.encode(text)

    def get_embeddings_batch(self, texts):

        self._ensure_embedding_model()
        return self.embedding_model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False
        )
