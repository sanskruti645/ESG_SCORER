import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ============================================
# 1. SETUP & INITIALIZATION
# ============================================

# Load models (run once)
print("Loading models...")
nlp = spacy.load('en_core_web_sm')
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Define ESG keywords (simplified)
ESG_KEYWORDS = {
    'E': ['carbon', 'emission', 'climate', 'renewable', 'pollution', 
          'waste', 'energy', 'water', 'environmental', 'sustainability',
          'greenhouse', 'eco', 'green', 'sustainable'],
    'S': ['employee', 'diversity', 'safety', 'community', 'labor',
          'health', 'training', 'social', 'inclusion', 'welfare',
          'worker', 'human', 'rights', 'equity'],
    'G': ['board', 'ethics', 'compliance', 'governance', 'transparency',
          'audit', 'risk', 'policy', 'accountability', 'disclosure',
          'management', 'control', 'corporate']
}

# Simple sentiment dictionary
POSITIVE_WORDS = {'strong', 'excellent', 'improve', 'reduce', 'efficient',
                  'sustainable', 'committed', 'leadership', 'progress', 'success'}
NEGATIVE_WORDS = {'risk', 'challenge', 'decline', 'issue', 'problem',
                  'violation', 'incident', 'breach', 'concern', 'failure'}

# ============================================
# 2. PREPROCESSING
# ============================================

def preprocess_text(text):
    """Clean and normalize text"""
    doc = nlp(text.lower())
    
    # Remove stopwords, punctuation, and lemmatize
    tokens = [token.lemma_ for token in doc 
              if not token.is_stop and not token.is_punct and len(token.text) > 2]
    
    clean_text = ' '.join(tokens)
    return clean_text, doc

# ============================================
# 3. TF-IDF RELEVANCE SCORE (R_C)
# ============================================

def calculate_relevance(clean_text, keywords):
    """Calculate TF-IDF relevance for ESG pillar"""
    try:
        vectorizer = TfidfVectorizer(vocabulary=keywords, lowercase=True)
        tfidf = vectorizer.fit_transform([clean_text])
        relevance = min(tfidf.sum(), 1.0)  # Cap at 1.0
        return float(relevance)
    except:
        return 0.0

# ============================================
# 4. SEMANTIC SIMILARITY SCORE (Sim_C)
# ============================================

def calculate_similarity(text, keywords):
    """Calculate cosine similarity using embeddings"""
    try:
        # Encode document and keyword phrase
        doc_embedding = embedder.encode(text, convert_to_tensor=False)
        keywords_phrase = ' '.join(keywords)
        theme_embedding = embedder.encode(keywords_phrase, convert_to_tensor=False)
        
        # Cosine similarity
        similarity = cosine_similarity([doc_embedding], [theme_embedding])[0][0]
        return float(similarity)
    except:
        return 0.0
    
# ============================================
# 5. SENTIMENT SCORE (S_C)
# ============================================

def calculate_sentiment(text, keywords):
    """Calculate sentiment on ESG-relevant sentences"""
    sentences = text.split('.')
    
    # Filter sentences containing ESG keywords
    relevant_sentences = [s for s in sentences 
                         if any(k in s.lower() for k in keywords)]
    
    if not relevant_sentences:
        return 0.0
    
    # Simple sentiment scoring
    sentiment_sum = 0
    for sentence in relevant_sentences[:5]:  # Limit to 5 sentences
        positive_count = sum(1 for word in POSITIVE_WORDS if word in sentence.lower())
        negative_count = sum(1 for word in NEGATIVE_WORDS if word in sentence.lower())
        
        if positive_count + negative_count > 0:
            sentiment_sum += (positive_count - negative_count) / (positive_count + negative_count)
    
    # Convert to 0-1 scale
    avg_sentiment = sentiment_sum / len(relevant_sentences)
    sentiment_score = (avg_sentiment + 1) / 2  # Convert from -1,1 to 0,1
    
    return max(0.0, min(1.0, sentiment_score))

# ============================================
# 6. ESG SCORING ENGINE
# ============================================

def calculate_esg_score(text):
    """
    Main function: Convert text to ESG scores
    
    Formula: E_C = α*R_C + β*Sim_C + γ*S_C
    Where: α=0.4, β=0.4, γ=0.2 (weights)
    """
    
    # Preprocess
    clean_text, _ = preprocess_text(text)
    
    scores = {}
    
    # Calculate for each pillar
    for pillar, keywords in ESG_KEYWORDS.items():
        # Calculate components
        R_C = calculate_relevance(clean_text, keywords)           # Relevance
        Sim_C = calculate_similarity(text, keywords)              # Similarity
        S_C = calculate_sentiment(text, keywords)                 # Sentiment
        
        # Weighted combination (weights: α=0.4, β=0.4, γ=0.2)
        pillar_score = (0.4 * R_C + 0.4 * Sim_C + 0.2 * S_C)
        
        # Convert to 0-100 scale
        scores[pillar] = pillar_score * 100
    
    # Overall ESG score (average of three pillars)
    overall_score = (scores['E'] + scores['S'] + scores['G']) / 3
    
    return scores, overall_score

# ============================================
# 7. VISUALIZATION & REPORTING
# ============================================

def print_esg_report(scores, overall_score):
    """Print formatted ESG report"""
    print("\n" + "="*50)
    print("ESG EVALUATION REPORT")
    print("="*50)
    
    pillar_names = {
        'E': 'Environmental',
        'S': 'Social',
        'G': 'Governance'
    }
    
    for pillar in ['E', 'S', 'G']:
        score = scores[pillar]
        bar_length = int(score / 5)  # 20-character bar
        bar = '█' * bar_length + '░' * (20 - bar_length)
        print(f"{pillar_names[pillar]:15} │{bar}│ {score:6.2f}/100")
    
    print("-"*50)
    bar_length = int(overall_score / 5)
    bar = '█' * bar_length + '░' * (20 - bar_length)
    print(f"{'OVERALL ESG':15} │{bar}│ {overall_score:6.2f}/100")
    print("="*50 + "\n")

# ============================================
# 8. USAGE EXAMPLE
# ============================================

if __name__ == "__main__":
    # Example sustainability report text
    sample_text = """
    Our company is committed to environmental sustainability. We have reduced 
    carbon emissions by 25% through renewable energy initiatives. Our solar panels 
    generate 40% of our facility's energy. We also implement waste reduction programs 
    and water conservation strategies.
    
    On social responsibility, we prioritize employee safety and diversity. We provide 
    comprehensive health and training programs for all workers. Our community engagement 
    initiatives support local educational programs. We have improved diversity in 
    leadership with 35% women in management roles.
    
    Governance is central to our operations. We maintain strong audit controls and 
    transparent reporting practices. Our board ensures accountability and ethical 
    compliance across all business decisions. We have established clear policies 
    on risk management and corporate governance.
    """
    
    # Run analysis
    print("\nProcessing ESG evaluation...\n")
    scores, overall = calculate_esg_score(sample_text)
    
    # Display results
    print_esg_report(scores, overall)
    
    # Detailed breakdown
    print("Detailed Scores:")
    print(f"  Environmental: {scores['E']:.2f}/100")
    print(f"  Social:        {scores['S']:.2f}/100")
    print(f"  Governance:    {scores['G']:.2f}/100")
    print(f"  Overall ESG:   {overall:.2f}/100")