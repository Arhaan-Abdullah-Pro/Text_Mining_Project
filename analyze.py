\
# analyze.py - Multilingual Review Analyzer (improved)
# Run: python analyze.py
import os
import re
import pandas as pd
from collections import Counter

# Optional imports
try:
    from langdetect import detect as _ldetect
    LANGDETECT_AVAILABLE = True
except Exception:
    LANGDETECT_AVAILABLE = False

try:
    import jieba
    JIEBA_AVAILABLE = True
except Exception:
    JIEBA_AVAILABLE = False

# --------------------- Sample data generator (keeps prototype integrity) ---------------------
def create_sample_data():
    # Minimal sample set (keeps same structure as your prototype)
    sample_reviews = {
        'review_text':[
            "This product is amazing! Fast shipping and great quality.",
            "Terrible quality. Broke after one day. Waste of money.",
            "Excelente producto, muy buena calidad. Llegó rápido.",
            "质量很好，物流很快。非常满意！",
            "Produit de qualité exceptionnelle. Je suis très content.",
            "Hervorragendes Produkt! Schnelle Lieferung."
        ],
        'rating':[5,1,5,5,5,5],
        'product_category':['Electronics','Electronics','Electronics','Electronics','Electronics','Electronics'],
        'product_name':['Wireless Headphones','USB Cable','Auriculares','无线耳机','Écouteurs Sans Fil','Kabellose Kopfhörer']
    }
    return pd.DataFrame(sample_reviews)

# --------------------- Improved language detection ---------------------
def detect_language(text):
    text = (text or "").strip()
    if not text:
        return 'unknown'
    if LANGDETECT_AVAILABLE and len(text) >= 20:
        try:
            code = _ldetect(text)
            # map common codes to names for readability
            mapping = {'zh-cn':'chinese','zh':'chinese','en':'english','es':'spanish','fr':'french','de':'german'}
            return mapping.get(code, code)
        except Exception:
            pass
    if any('\\u4e00' <= ch <= '\\u9fff' for ch in text):
        return 'chinese'
    if re.search(r'[áéíóúñ¿¡]', text, re.IGNORECASE):
        return 'spanish'
    if re.search(r'[àâçèéêëîïôùûüœ]', text, re.IGNORECASE):
        return 'french'
    if re.search(r'[äöüß]', text, re.IGNORECASE):
        return 'german'
    return 'english'

# --------------------- Improved sentiment analysis (token-aware, negation window) ---------------------
def _make_word_pattern(word):
    return re.compile(r'\\b' + re.escape(word) + r'\\b', re.IGNORECASE)

POSITIVE_WORDS = [ _make_word_pattern(w) for w in [
    'amazing','great','love','excellent','perfect','good','recommend','fantastic','impressed',
    'outstanding','satisfied','happy','best','worth','comfortable','durable',
    'excelente','buena','perfecto','satisfecho','increíble','feliz',
    'excellent','fantastique','satisfait','hervorragendes','gut','ausgezeichnet',
    '很好','满意','推荐','非常好','棒','喜欢','完美','最好'
] ]

NEGATIVE_WORDS = [ _make_word_pattern(w) for w in [
    'terrible','horrible','broke','waste','damaged','bad','poor','disappointed','defective',
    'cheap','overpriced','broken','stopped','wrong','misleading','complicated',
    'mala','malo','decepcionado','no funciona','dañado','barato','caro','rompió',
    'mauvaise','lente','endommagé','tombé','panne','cassé','insuffisant',
    'schlechte','nicht','enttäuscht','kaputt','beschädigt','billig','teuer',
    '太差','不值','有问题','差','坏','贵','慢'
] ]

NEGATION_WORDS = set(['not','no','never','sin','nicht','nunca','jamais','没','不'])

def _count_matches(patterns, text):
    return sum(1 for p in patterns if p.search(text))

def analyze_sentiment(text, rating):
    text = (text or "")
    text_lower = text.lower()
    pos_count = _count_matches(POSITIVE_WORDS, text_lower)
    neg_count = _count_matches(NEGATIVE_WORDS, text_lower)

    tokens = re.findall(r"\\w+|[^\\s\\w]", text_lower, re.UNICODE)
    # simple negation handling: reduce counts if negation near sentiment words
    WINDOW = 3
    for i, tok in enumerate(tokens):
        if tok in NEGATION_WORDS:
            window = " ".join(tokens[i+1:i+1+WINDOW])
            for p in POSITIVE_WORDS:
                if p.search(window):
                    pos_count = max(0, pos_count - 1)
            for p in NEGATIVE_WORDS:
                if p.search(window):
                    neg_count = max(0, neg_count - 1)

    if rating >= 4 or pos_count > neg_count:
        sentiment = 'Positive'
        confidence = 0.75 + (rating / 20) + (pos_count * 0.05)
    elif rating <= 2 or neg_count > pos_count:
        sentiment = 'Negative'
        confidence = 0.70 + ((5 - rating) / 20) + (neg_count * 0.05)
    else:
        sentiment = 'Neutral'
        confidence = 0.60 + (abs(3 - rating) / 10)
    confidence = min(confidence, 0.99)
    return sentiment, round(confidence, 2)

# --------------------- Topic extraction (regex + optional jieba for Chinese) ---------------------
TOPIC_MAPPING = {
    'Product Quality': ['quality','broke','works','materials','build','durable','sturdy','reliable','calidad','funciona','材料','做工','质量'],
    'Shipping/Delivery': ['shipping','arrived','delivery','delayed','envío','llegó','entrega','物流','送达','到货'],
    'Customer Service': ['customer service','service','support','replaced','servicio al cliente','客服','服务','售后'],
    'Price/Value': ['price','value','money','waste','expensive','overpriced','precio','valor','贵','便宜','性价比'],
    'Damage Issues': ['damaged','broken','defective','dañado','破','损坏','坏'],
    'Battery Life': ['battery','charge','drain','电池','续航'],
    'Design/Comfort': ['design','comfortable','size','fit','设计','舒适']
}

# precompile patterns
TOPIC_PATTERNS = {}
for topic, kws in TOPIC_MAPPING.items():
    pats = []
    for kw in kws:
        if re.search(r'[\\u4e00-\\u9fff]', kw):
            pats.append(re.compile(re.escape(kw)))
        else:
            pats.append(re.compile(r'\\b' + re.escape(kw) + r'\\b', re.IGNORECASE))
    TOPIC_PATTERNS[topic] = pats

def extract_topics(text, lang_hint=None):
    if not text:
        return ['General Feedback']
    check_text = text
    if lang_hint and 'chinese' in lang_hint and JIEBA_AVAILABLE:
        check_text = " ".join(jieba.cut(text))
    check_text = check_text.lower()
    found = []
    for topic, pats in TOPIC_PATTERNS.items():
        if any(p.search(check_text) for p in pats):
            found.append(topic)
    return found or ['General Feedback']

# --------------------- Analysis & IO ---------------------
def analyze_df(df):
    df = df.copy()
    df['detected_language'] = df['review_text'].apply(detect_language)
    df[['sentiment','confidence']] = df.apply(lambda r: pd.Series(analyze_sentiment(r['review_text'], r['rating'])), axis=1)
    df['topics'] = df.apply(lambda r: extract_topics(r['review_text'], r['detected_language']), axis=1)
    return df

def main():
    print("Running multilingual review analyzer (improved prototype)...")
    df = create_sample_data()
    out = analyze_df(df)
    os.makedirs('output', exist_ok=True)
    out.to_csv('output/multilingual_review_analysis.csv', index=False, encoding='utf-8-sig')
    summary = {
        'total_reviews': len(out),
        'languages': out['detected_language'].nunique(),
        'avg_rating': round(out['rating'].mean(),2),
        'positive_pct': round((out['sentiment']=='Positive').sum()/len(out)*100,1)
    }
    import json
    with open('output/review_summary_stats.json','w',encoding='utf-8') as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)
    print("Output saved to ./output/")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
