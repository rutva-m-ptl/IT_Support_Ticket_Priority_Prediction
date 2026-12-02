# ==========================================
# 1. IMPORT LIBRARIES & SETUP
# ==========================================
import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy.sparse import hstack
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGBM = False

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="AI Support Desk & Ticket Triage",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Download NLTK Corpora safely
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

# Define Base Directory Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, '../models')
DATASET_PATH = os.path.join(BASE_DIR, '../datasets/cleaned_tickets.csv')
FEEDBACK_LOG_PATH = os.path.join(BASE_DIR, '../datasets/feedback_logs.csv')

# Feature Schema Constants (Aligned with updated 04_feature_engineering & 05_model_training)
CAT_COLS = ['product_area', 'issue_type', 'customer_segment', 'channel', 'platform']
NUM_COLS = [
    'char_count',
    'word_count',
    'avg_word_len',
    'exclamation_count',
    'question_count',
    'uppercase_ratio',
    'urgency_keyword_count'
]
URGENCY_PATTERN = (
    r'(?i)\b(urgent|asap|immediately|critical|down|outage|crash|broken|blocker|'
    r'emergency|security|breach|failed|error|stuck|cannot access|production|prod|'
    r'sev1|p1|offline|unusable)\b'
)
MAX_WORD_CAP = 200  # Matches outlier truncation cap from 03_data_preprocessing.ipynb


# Load Model Artifacts (Supports unified preprocessor.pkl + cloud fallback if pickle versions differ)
@st.cache_resource(show_spinner="Initializing AI model pipeline...")
def load_artifacts():
    preprocessor_path = os.path.join(MODEL_DIR, 'preprocessor.pkl')
    model_path = os.path.join(MODEL_DIR, 'priority_classifier_model.pkl')

    try:
        if os.path.exists(preprocessor_path) and os.path.exists(model_path):
            preprocessor = joblib.load(preprocessor_path)
            model = joblib.load(model_path)
            tfidf = preprocessor.named_transformers_['text']
            ohe = preprocessor.named_transformers_['cat']
            return preprocessor, tfidf, ohe, model
    except Exception:
        pass  # Fall back to fitting directly on the server if OS/Python pickle versions differ

    # Server-side self-healing fallback
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH, engine='c', low_memory=False)
    else:
        df = pd.DataFrame({
            'cleaned_message': ['system crash login', 'invoice address update needed'] * 10,
            'product_area': ['authentication', 'billing'] * 10,
            'issue_type': ['bug', 'account_access'] * 10,
            'customer_segment': ['enterprise', 'individual'] * 10,
            'channel': ['portal', 'email'] * 10,
            'platform': ['web', 'windows'] * 10,
            'priority': ['urgent', 'low'] * 10
        })

    df['cleaned_message'] = df['cleaned_message'].fillna('').astype(str)
    raw_msg = df['message'].fillna('').astype(str) if 'message' in df.columns else df['cleaned_message']

    for col in CAT_COLS:
        if col not in df.columns:
            df[col] = 'missing'
        df[col] = df[col].fillna('missing').astype(str)

    msg = df['cleaned_message']
    df['char_count'] = msg.str.len()
    df['word_count'] = msg.str.split().str.len()
    df['avg_word_len'] = df['char_count'] / (df['word_count'] + 1)
    df['exclamation_count'] = raw_msg.str.count(r'!')
    df['question_count'] = raw_msg.str.count(r'\?')
    df['uppercase_ratio'] = raw_msg.apply(lambda s: sum(1 for c in s if c.isupper()) / (len(s) + 1))
    df['urgency_keyword_count'] = msg.str.count(URGENCY_PATTERN)

    feature_cols = ['cleaned_message'] + CAT_COLS + NUM_COLS
    X_train, _, y_train, _ = train_test_split(
        df[feature_cols], df['priority'], test_size=0.2, random_state=42, stratify=df['priority']
    )

    preprocessor = ColumnTransformer([
        (
            'text',
            TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3, sublinear_tf=True),
            'cleaned_message'
        ),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT_COLS),
        ('num', RobustScaler(), NUM_COLS)
    ])
    X_train_t = preprocessor.fit_transform(X_train)
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train) ** 0.5

    if HAS_LGBM:
        model = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        model.fit(X_train_t, y_train, sample_weight=sample_weights)
    else:
        model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        model.fit(X_train_t, y_train, sample_weight=sample_weights)

    tfidf = preprocessor.named_transformers_['text']
    ohe = preprocessor.named_transformers_['cat']
    return preprocessor, tfidf, ohe, model


# Fast-loading cached dataset loader
@st.cache_data(show_spinner="Loading ticket dataset...")
def load_dataset():
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(
            DATASET_PATH,
            engine='c',
            low_memory=False
        )
        df['cleaned_message'] = df['cleaned_message'].fillna('')
        if 'initial_message' not in df.columns:
            df['initial_message'] = df['cleaned_message']

        # Keep columns as standard objects to prevent Categorical aggregation errors with Plotly/Pandas
        string_cols = ['product_area', 'issue_type', 'customer_segment', 'channel', 'platform', 'customer_sentiment', 'priority']
        for col in string_cols:
            if col in df.columns:
                df[col] = df[col].astype(str)
        return df
    else:
        return pd.DataFrame({
            'initial_message': ['System crash on login', 'Invoice address update needed'],
            'cleaned_message': ['system crash login', 'invoice address update needed'],
            'product_area': ['authentication', 'billing'],
            'issue_type': ['bug', 'account_access'],
            'customer_segment': ['enterprise', 'individual'],
            'channel': ['portal', 'email'],
            'platform': ['web', 'windows'],
            'customer_sentiment': ['very_negative', 'neutral'],
            'priority': ['urgent', 'low']
        })


preprocessor, tfidf, ohe, model = load_artifacts()
df_tickets = load_dataset()

# Initialize Navigation Session State
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Dataset Overview"

# ==========================================
# 2. CUSTOM PROFESSIONAL CSS STYLING
# ==========================================
st.markdown("""
<style>
    /* Global Background & Base Typography */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p {
        color: #F8FAFC !important;
    }
    
    /* Sidebar Radio Buttons */
    div[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
        color: #CBD5E1 !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        transition: all 0.2s ease-in-out !important;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        border-color: #0EA5E9 !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {
        background-color: #0284C7 !important;
        border-color: #38BDF8 !important;
        color: #FFFFFF !important;
    }
    
    /* Metric Cards */
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 20px;
    }

    /* Explanation Banner */
    .info-card {
        background-color: #EFF6FF;
        border-left: 4px solid #0284C7;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 24px;
    }
    
    /* Filter Bar Header Accent */
    .filter-section-title {
        color: #0F172A;
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        letter-spacing: 0.3px;
    }
    
    /* Dropdown Styling */
    .stSelectbox label, .stTextInput label {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        margin-bottom: 4px !important;
    }
    .stSelectbox div[data-baseweb="select"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        color: #0F172A !important;
        font-weight: 500 !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
    }
    .stSelectbox div[data-baseweb="select"]:hover {
        border-color: #0284C7 !important;
    }

    /* Banners */
    .sla-risk-banner {
        background-color: #FEF2F2;
        border: 2px solid #EF4444;
        color: #991B1B;
        padding: 14px;
        border-radius: 8px;
        font-weight: 700;
        margin-bottom: 16px;
        text-align: center;
    }
    .highlight-keyword {
        background-color: #FEF08A;
        color: #854D0E;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
    }
    
    /* Buttons */
    .stMainBlockContainer .stButton > button {
        background-color: #0284C7 !important;
        color: #FFFFFF !important;
        border: none !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 12px 24px !important;
        width: 100%;
        box-shadow: 0 4px 6px -1px rgba(2, 132, 199, 0.3) !important;
    }
    .stMainBlockContainer .stButton > button:hover {
        background-color: #0369A1 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. HELPER FUNCTIONS & BUSINESS LOGIC
# ==========================================
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

SLA_MAP = {
    'urgent': {'time': '2 Hours SLA', 'color': '#EF4444'},
    'high': {'time': '8 Hours SLA', 'color': '#F97316'},
    'medium': {'time': '24 Hours SLA', 'color': '#3B82F6'},
    'low': {'time': '48 Hours SLA', 'color': '#10B981'}
}

ROUTING_MAP = {
    'authentication': 'Identity & Access Team (IAM)',
    'billing': 'Billing & Financial Ops',
    'api_integration': 'Developer Relations & API Team',
    'data_export': 'Data Engineering Group',
    'reporting': 'Business Intelligence Support',
    'mobile_app': 'Mobile Client Support'
}

CRITICAL_KEYWORDS = [
    'crash', 'breach', 'emergency', 'outage', 'offline',
    'locked out', 'database down', 'charged twice', 'billed double',
    'production', 'sev1', 'p1', 'unusable'
]


def clean_text(text):
    """Sanitizes raw ticket text, preserves urgency punctuation, and caps length outliers."""
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', ' url_link ', text)
    text = re.sub(r'\S+@\S+', ' email_addr ', text)
    text = re.sub(r'[^a-z0-9\s!?.,-]', ' ', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    if len(words) > MAX_WORD_CAP:
        words = words[:MAX_WORD_CAP]
    return " ".join(words)


def extract_numerical_signals(raw_text, cleaned_msg):
    """Computes the 7 engineered numerical signals expected by the updated preprocessor.pkl."""
    raw_str = str(raw_text or '')
    clean_str = str(cleaned_msg or '')
    char_count = len(clean_str)
    word_count = len(clean_str.split())
    avg_word_len = char_count / (word_count + 1)
    exclamation_count = raw_str.count('!')
    question_count = raw_str.count('?')
    uppercase_ratio = sum(1 for c in raw_str if c.isupper()) / (len(raw_str) + 1)
    urgency_keyword_count = len(re.findall(URGENCY_PATTERN, clean_str))
    return {
        'char_count': char_count,
        'word_count': word_count,
        'avg_word_len': avg_word_len,
        'exclamation_count': exclamation_count,
        'question_count': question_count,
        'uppercase_ratio': uppercase_ratio,
        'urgency_keyword_count': urgency_keyword_count
    }


def highlight_keywords_in_text(raw_text):
    pattern = re.compile(r'\b(' + '|'.join(re.escape(word) for word in CRITICAL_KEYWORDS) + r')\b', re.IGNORECASE)
    highlighted = pattern.sub(r'<span class="highlight-keyword">\1</span>', raw_text)
    return highlighted


def apply_domain_business_rules(raw_text, issue_type, raw_probs, classes):
    prob_dict = dict(zip(classes, raw_probs))
    text_lower = raw_text.lower()

    urgent_keywords = ['crash', 'breach', 'emergency', 'outage', 'offline', 'locked out', 'database down', 'sev1', 'p1']
    high_keywords = ['charged twice', 'billed double', 'duplicate charge', '2fa not working', 'production']
    low_keywords = ['billing address', 'contact name', 'update invoice', 'customize dashboard']

    if any(kw in text_lower for kw in urgent_keywords) or issue_type == 'security_concern':
        prob_dict['urgent'] = prob_dict.get('urgent', 0) + 0.55
        prob_dict['high'] = prob_dict.get('high', 0) + 0.25
    elif any(kw in text_lower for kw in high_keywords):
        prob_dict['high'] = prob_dict.get('high', 0) + 0.50
        prob_dict['medium'] = prob_dict.get('medium', 0) + 0.20
    elif any(kw in text_lower for kw in low_keywords):
        prob_dict['low'] = prob_dict.get('low', 0) + 0.55

    total_score = sum(prob_dict.values())
    adjusted_probs = {k: v / total_score for k, v in prob_dict.items()}

    top_class = max(adjusted_probs, key=adjusted_probs.get)
    confidence = adjusted_probs[top_class] * 100

    return top_class, adjusted_probs, confidence


def predict_single_ticket(text, prod, issue, seg, chan, plat):
    cleaned_msg = clean_text(text)
    num_signals = extract_numerical_signals(text, cleaned_msg)

    row_dict = {
        'cleaned_message': cleaned_msg,
        'product_area': str(prod or 'missing').strip().lower(),
        'issue_type': str(issue or 'missing').strip().lower(),
        'customer_segment': str(seg or 'missing').strip().lower(),
        'channel': str(chan or 'missing').strip().lower(),
        'platform': str(plat or 'missing').strip().lower(),
        **num_signals
    }
    input_df = pd.DataFrame([row_dict])

    if preprocessor is not None:
        feature_cols = ['cleaned_message'] + CAT_COLS + NUM_COLS
        X_full = preprocessor.transform(input_df[feature_cols])
    else:
        X_text = tfidf.transform([cleaned_msg])
        X_cat = ohe.transform(input_df[CAT_COLS])
        X_full = hstack([X_text, X_cat])

    if type(model).__name__ == "HistGradientBoostingClassifier" and hasattr(X_full, "toarray"):
        X_full = X_full.toarray()

    raw_probs = model.predict_proba(X_full)[0]
    return apply_domain_business_rules(text, issue, raw_probs, model.classes_)


def save_feedback(raw_text, original_pred, corrected_pred, agent_notes):
    os.makedirs(os.path.dirname(FEEDBACK_LOG_PATH), exist_ok=True)
    new_entry = pd.DataFrame([{
        'timestamp': pd.Timestamp.now(),
        'ticket_text': raw_text,
        'original_prediction': original_pred,
        'corrected_priority': corrected_pred,
        'agent_notes': agent_notes
    }])
    if os.path.exists(FEEDBACK_LOG_PATH):
        new_entry.to_csv(FEEDBACK_LOG_PATH, mode='a', header=False, index=False)
    else:
        new_entry.to_csv(FEEDBACK_LOG_PATH, mode='w', header=True, index=False)


def format_feature_name(name):
    """Converts raw model/ColumnTransformer feature names into clean, non-technical labels."""
    clean_name = re.sub(r'^(text__|cat__|num__)', '', name)

    num_label_map = {
        'char_count': 'Numerical Signal: Character Length',
        'word_count': 'Numerical Signal: Word Count',
        'avg_word_len': 'Numerical Signal: Average Word Length',
        'exclamation_count': 'Numerical Signal: Exclamation Count (!)',
        'question_count': 'Numerical Signal: Question Mark Count (?)',
        'uppercase_ratio': 'Numerical Signal: Capitalization Ratio (CAPS)',
        'urgency_keyword_count': 'Numerical Signal: Urgency Keyword Matches'
    }
    if clean_name in num_label_map:
        return num_label_map[clean_name]

    if clean_name.startswith('product_area_'):
        return f"Product Area: {clean_name.replace('product_area_', '').replace('_', ' ').title()}"
    elif clean_name.startswith('issue_type_'):
        return f"Issue Type: {clean_name.replace('issue_type_', '').replace('_', ' ').title()}"
    elif clean_name.startswith('customer_segment_'):
        return f"Customer Tier: {clean_name.replace('customer_segment_', '').replace('_', ' ').title()}"
    elif clean_name.startswith('channel_'):
        return f"Channel: {clean_name.replace('channel_', '').replace('_', ' ').title()}"
    elif clean_name.startswith('platform_'):
        return f"Platform: {clean_name.replace('platform_', '').replace('_', ' ').title()}"
    else:
        return f"Word Keyword: '{clean_name.replace('_', ' ')}'"


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================
with st.sidebar:
    st.markdown("<h2 style='margin-bottom:0; color:#FFFFFF; font-weight:700; font-size:1.35rem;'>AI SUPPORT DESK</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#38BDF8; font-size:0.8rem; font-weight:500; margin-top:2px;'>Automated Priority Classification & Intelligent Team Routing</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("<p style='color:#94A3B8; font-weight:600; font-size:0.75rem; letter-spacing:1px; margin-bottom:12px;'>NAVIGATION MENU</p>", unsafe_allow_html=True)
    
    nav_option = st.radio(
        label="Select Page",
        options=[
            "Dataset Overview",
            "Charts & Analytics",
            "Model Details & XAI",
            "Single Ticket Prediction"
        ],
        label_visibility="collapsed"
    )

# ==========================================
# 5. PAGE VIEW ROUTING
# ==========================================

# ------------------------------------------
# PAGE 1: DATASET OVERVIEW
# ------------------------------------------
if nav_option == "Dataset Overview":
    st.markdown("<h1 style='color:#0F172A; font-weight:700;'>Dataset Overview & Data Health</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#475569;'>Comprehensive analysis and inspection of support ticket ingestion records across model training iterations.</p>", unsafe_allow_html=True)

    # Calculate Data Health Metrics
    total_records = len(df_tickets)
    null_count = df_tickets.isnull().sum().sum()
    total_cells = df_tickets.shape[0] * df_tickets.shape[1]
    data_quality_score = ((total_cells - null_count) / total_cells) * 100 if total_cells > 0 else 100

    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    with col_m1:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color:#64748B; font-size:0.78rem; font-weight:600; margin:0;'>TOTAL TICKETS</p>
            <h2 style='color:#0F172A; margin:4px 0 0 0; font-weight:700;'>{total_records:,}</h2>
            <p style='color:#64748B; font-size:0.75rem; margin:2px 0 0 0;'>Ingested rows</p>
        </div>
        """, unsafe_allow_html=True)
    with col_m2:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color:#64748B; font-size:0.78rem; font-weight:600; margin:0;'>PRODUCT AREAS</p>
            <h2 style='color:#0F172A; margin:4px 0 0 0; font-weight:700;'>{df_tickets['product_area'].nunique() if 'product_area' in df_tickets.columns else 0}</h2>
            <p style='color:#64748B; font-size:0.75rem; margin:2px 0 0 0;'>Unique modules</p>
        </div>
        """, unsafe_allow_html=True)
    with col_m3:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color:#64748B; font-size:0.78rem; font-weight:600; margin:0;'>ISSUE CATEGORIES</p>
            <h2 style='color:#0F172A; margin:4px 0 0 0; font-weight:700;'>{df_tickets['issue_type'].nunique() if 'issue_type' in df_tickets.columns else 0}</h2>
            <p style='color:#64748B; font-size:0.75rem; margin:2px 0 0 0;'>Unique categories</p>
        </div>
        """, unsafe_allow_html=True)
    with col_m4:
        st.markdown("""
        <div class='metric-card'>
            <p style='color:#64748B; font-size:0.78rem; font-weight:600; margin:0;'>PREDICTION CLASSES</p>
            <h2 style='color:#0284C7; margin:4px 0 0 0; font-weight:700;'>4 Levels</h2>
            <p style='color:#64748B; font-size:0.75rem; margin:2px 0 0 0;'>Urgent/High/Med/Low</p>
        </div>
        """, unsafe_allow_html=True)
    with col_m5:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color:#64748B; font-size:0.78rem; font-weight:600; margin:0;'>DATA QUALITY</p>
            <h2 style='color:#10B981; margin:4px 0 0 0; font-weight:700;'>{data_quality_score:.1f}%</h2>
            <p style='color:#64748B; font-size:0.75rem; margin:2px 0 0 0;'>Schema completeness</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # --- INTERACTIVE DATASET SEARCH & FILTER PANEL ---
    st.markdown("<div class='filter-section-title'>DATA EXPLORER & SEARCH FILTERS</div>", unsafe_allow_html=True)
    
    col_f1, col_f2, col_f3, col_f4 = st.columns(4)
    
    prod_list = ['All'] + sorted(df_tickets['product_area'].dropna().unique().tolist()) if 'product_area' in df_tickets.columns else ['All']
    issue_list = ['All'] + sorted(df_tickets['issue_type'].dropna().unique().tolist()) if 'issue_type' in df_tickets.columns else ['All']
    prio_list = ['All'] + sorted(df_tickets['priority'].dropna().unique().tolist()) if 'priority' in df_tickets.columns else ['All']
    
    with col_f1:
        sel_prod = st.selectbox("Filter Product Area", prod_list, key="ov_prod")
    with col_f2:
        sel_issue = st.selectbox("Filter Issue Category", issue_list, key="ov_issue")
    with col_f3:
        sel_prio = st.selectbox("Filter Priority Tag", prio_list, key="ov_prio")
    with col_f4:
        search_query = st.text_input("Search Text Narrative", placeholder="e.g. crash, login, invoice...", key="ov_search")

    filtered_overview_df = df_tickets.copy()
    
    if sel_prod != 'All':
        filtered_overview_df = filtered_overview_df[filtered_overview_df['product_area'] == sel_prod]
    if sel_issue != 'All':
        filtered_overview_df = filtered_overview_df[filtered_overview_df['issue_type'] == sel_issue]
    if sel_prio != 'All' and 'priority' in filtered_overview_df.columns:
        filtered_overview_df = filtered_overview_df[filtered_overview_df['priority'] == sel_prio]
    if search_query.strip():
        search_col = 'initial_message' if 'initial_message' in filtered_overview_df.columns else 'cleaned_message'
        filtered_overview_df = filtered_overview_df[
            filtered_overview_df[search_col].astype(str).str.contains(search_query, case=False, na=False)
        ]

    st.markdown(f"<p style='color:#64748B; font-size:0.85rem; margin-top:6px;'>Showing <strong>{len(filtered_overview_df):,}</strong> matching records out of <strong>{len(df_tickets):,}</strong> total entries</p>", unsafe_allow_html=True)

    # Data Table View
    st.dataframe(filtered_overview_df, use_container_width=True, height=380)

    # --- EXPANDABLE SCHEMA DETAILS ---
    with st.expander("View Dataset Schema & Field Descriptions"):
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("""
            #### Primary Data Fields
            * **`initial_message`**: Raw ticket narrative text submitted by end users.
            * **`cleaned_message`**: Deduplicated, sanitized & outlier-capped text output ready for TF-IDF encoding.
            * **`product_area`**: System module associated with the issue (e.g., Billing, Mobile App).
            * **`issue_type`**: Classification of failure type (e.g., Bug, Security Concern).
            """)
        with col_s2:
            st.markdown("""
            #### Metadata & Engineered Attributes
            * **`customer_segment`**: Tier of customer account (Enterprise, Small Business, Individual).
            * **`channel`**: Channel used to open ticket (Web Form, In-App, Email, Chat).
            * **`platform`**: Platform OS/Client (Web, iOS, Android, Windows).
            * **`uppercase_ratio` & `urgency_keyword_count`**: Engineered text urgency & formatting intensity metrics.
            * **`word_count` / `char_count`**: Outlier-capped text length signals.
            * **`priority`**: Ground truth SLA target (Urgent, High, Medium, Low).
            """)

# ------------------------------------------
# PAGE 2: CHARTS & ANALYTICS
# ------------------------------------------
elif nav_option == "Charts & Analytics":
    st.markdown("<h1 style='color:#0F172A; font-weight:700;'>Charts & Interactive Analytics</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#475569;'>Interactive distribution visualizations and text keyword extraction across ticket logs.</p>", unsafe_allow_html=True)
    
    st.markdown("<div class='filter-section-title'>GLOBAL ANALYTICS FILTERS</div>", unsafe_allow_html=True)
    
    prod_options = ['All'] + sorted(df_tickets['product_area'].dropna().unique().tolist()) if 'product_area' in df_tickets.columns else ['All']
    seg_options = ['All'] + sorted(df_tickets['customer_segment'].dropna().unique().tolist()) if 'customer_segment' in df_tickets.columns else ['All']
    chan_options = ['All'] + sorted(df_tickets['channel'].dropna().unique().tolist()) if 'channel' in df_tickets.columns else ['All']
    prio_options = ['All'] + ['urgent', 'high', 'medium', 'low']
    
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        selected_prod = st.selectbox("Product Area", prod_options)
    with f_col2:
        selected_seg = st.selectbox("Customer Segment", seg_options)
    with f_col3:
        selected_chan = st.selectbox("Channel", chan_options)
    with f_col4:
        selected_prio = st.selectbox("Priority Level", prio_options)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    filtered_df = df_tickets.copy()
    if selected_prod != 'All':
        filtered_df = filtered_df[filtered_df['product_area'] == selected_prod]
    if selected_seg != 'All':
        filtered_df = filtered_df[filtered_df['customer_segment'] == selected_seg]
    if selected_chan != 'All':
        filtered_df = filtered_df[filtered_df['channel'] == selected_chan]
    if selected_prio != 'All' and 'priority' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['priority'] == selected_prio]

    st.markdown(f"<p style='color:#475569; font-size:0.9rem;'>Displaying <strong>{len(filtered_df):,}</strong> filtered ticket records out of <strong>{len(df_tickets):,}</strong> total</p>", unsafe_allow_html=True)
    
    if len(filtered_df) == 0:
        st.warning("No tickets match the selected filter combination. Please adjust your filter selections.")
    else:
        col_c1, col_c2 = st.columns(2)
        
        with col_c1:
            st.markdown("<h3 style='color:#0F172A; font-weight:600;'>Priority Class Distribution</h3>", unsafe_allow_html=True)
            if 'priority' in filtered_df.columns:
                p_counts = filtered_df['priority'].value_counts().reset_index()
                p_counts.columns = ['Priority Level', 'Ticket Count']
                
                fig1 = px.bar(
                    p_counts, x='Priority Level', y='Ticket Count', color='Priority Level',
                    color_discrete_map={'low': '#10B981', 'medium': '#3B82F6', 'high': '#F97316', 'urgent': '#EF4444'},
                    text='Ticket Count'
                )
                fig1.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#0F172A'), xaxis=dict(showgrid=False),
                    yaxis=dict(showgrid=True, gridcolor='#E2E8F0'), showlegend=False,
                    margin=dict(l=20, r=20, t=20, b=20)
                )
                fig1.update_traces(textposition='outside')
                st.plotly_chart(fig1, use_container_width=True)
                
        with col_c2:
            st.markdown("<h3 style='color:#0F172A; font-weight:600;'>Tickets by Product Area</h3>", unsafe_allow_html=True)
            if 'product_area' in filtered_df.columns:
                pa_counts = filtered_df['product_area'].value_counts().reset_index()
                pa_counts.columns = ['Product Area', 'Ticket Count']
                fig2 = px.bar(
                    pa_counts, y='Product Area', x='Ticket Count', orientation='h',
                    color_discrete_sequence=['#0284C7'], text='Ticket Count'
                )
                fig2.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#0F172A'), xaxis=dict(showgrid=True, gridcolor='#E2E8F0'),
                    yaxis=dict(showgrid=False, categoryorder='total ascending'),
                    margin=dict(l=20, r=20, t=20, b=20)
                )
                fig2.update_traces(textposition='outside')
                st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")
        
        col_c3, col_c4 = st.columns(2)
        with col_c3:
            st.markdown("<h3 style='color:#0F172A; font-weight:600;'>Channel Distribution</h3>", unsafe_allow_html=True)
            if 'channel' in filtered_df.columns:
                ch_counts = filtered_df['channel'].value_counts().reset_index()
                ch_counts.columns = ['Channel', 'Count']
                fig3 = px.pie(
                    ch_counts, names='Channel', values='Count', hole=0.45,
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), margin=dict(l=20, r=20, t=20, b=20))
                st.plotly_chart(fig3, use_container_width=True)
                
        with col_c4:
            st.markdown("<h3 style='color:#0F172A; font-weight:600;'>Issue Type Breakdown</h3>", unsafe_allow_html=True)
            if 'issue_type' in filtered_df.columns:
                it_counts = filtered_df['issue_type'].value_counts().reset_index()
                it_counts.columns = ['Issue Type', 'Count']
                fig4 = px.pie(
                    it_counts, names='Issue Type', values='Count', hole=0.45,
                    color_discrete_sequence=px.colors.qualitative.Pastel
                )
                fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), margin=dict(l=20, r=20, t=20, b=20))
                st.plotly_chart(fig4, use_container_width=True)

        st.markdown("---")
        
        col_c5, col_c6 = st.columns(2)
        
        with col_c5:
            st.markdown("<h3 style='color:#0F172A; font-weight:600;'>Multi-Level Category Hierarchy</h3>", unsafe_allow_html=True)
            if all(col in filtered_df.columns for col in ['product_area', 'issue_type', 'priority']):
                sun_df = filtered_df.astype({'product_area': str, 'issue_type': str, 'priority': str})
                fig_sun = px.sunburst(
                    sun_df, path=['product_area', 'issue_type', 'priority'],
                    color='priority',
                    color_discrete_map={'low': '#10B981', 'medium': '#3B82F6', 'high': '#F97316', 'urgent': '#EF4444'}
                )
                fig_sun.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_sun, use_container_width=True)
                
        with col_c6:
            st.markdown("<h3 style='color:#0F172A; font-weight:600;'>Top Keyword Frequency</h3>", unsafe_allow_html=True)
            all_text = " ".join(filtered_df['cleaned_message'].dropna().astype(str)).split()
            word_counts = Counter(all_text).most_common(15)
            
            if word_counts:
                wc_df = pd.DataFrame(word_counts, columns=['Keyword', 'Frequency']).sort_values('Frequency', ascending=True)
                fig_bar_kw = px.bar(
                    wc_df, y='Keyword', x='Frequency', orientation='h',
                    color_discrete_sequence=['#38BDF8'], text='Frequency'
                )
                fig_bar_kw.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#0F172A'), xaxis=dict(showgrid=True, gridcolor='#E2E8F0'),
                    yaxis=dict(showgrid=False), margin=dict(l=20, r=20, t=20, b=20)
                )
                fig_bar_kw.update_traces(textposition='outside')
                st.plotly_chart(fig_bar_kw, use_container_width=True)

# ------------------------------------------
# PAGE 3: MODEL DETAILS & XAI FEATURE IMPORTANCE
# ------------------------------------------
elif nav_option == "Model Details & XAI":
    st.markdown("<h1 style='color:#0F172A; font-weight:700;'>Model Configuration & Explainability (XAI)</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#475569;'>Understand how the AI model evaluates ticket text and customer details to make priority decisions.</p>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class='info-card'>
        <h4 style='color:#0369A1; margin:0 0 6px 0; font-weight:700;'>How to Read This Dashboard</h4>
        <p style='color:#1E293B; margin:0; font-size:0.92rem; line-height:1.6;'>
            Every support ticket combines text signals (words, punctuation, capitalization) and ticket metadata (product area, issue type, customer tier). 
            The AI model weighs these factors together to assign a final priority score. <strong>Longer bars indicate a factor that has a higher impact on decisions.</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Extract feature names & normalized importances dynamically
    if preprocessor is not None:
        all_feature_names = preprocessor.get_feature_names_out()
    else:
        tfidf_feature_names = tfidf.get_feature_names_out()
        cat_feature_names = ohe.get_feature_names_out()
        all_feature_names = np.concatenate([tfidf_feature_names, cat_feature_names])

    if hasattr(model, 'feature_importances_'):
        raw_imp = model.feature_importances_.astype(float)
        # Normalize split-count importances (e.g., LightGBM) to relative share (0 to 1)
        importances = raw_imp / raw_imp.sum() if raw_imp.sum() > 0 else raw_imp
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_).mean(axis=0)
    else:
        importances = np.zeros(len(all_feature_names))

    total_features_count = len(all_feature_names)
    raw_cls_name = type(model).__name__
    model_arch_map = {
        'LGBMClassifier': 'LightGBM Gradient Boosting',
        'RandomForestClassifier': 'Random Forest Classifier',
        'LogisticRegression': 'Logistic Regression',
        'HistGradientBoostingClassifier': 'HistGradientBoosting'
    }
    model_arch_name = model_arch_map.get(raw_cls_name, raw_cls_name)

    col_x1, col_x2, col_x3 = st.columns(3)
    with col_x1:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color:#64748B; font-size:0.8rem; font-weight:600; margin:0;'>MODEL ARCHITECTURE</p>
            <h3 style='color:#0F172A; margin:4px 0 0 0; font-weight:700;'>{model_arch_name}</h3>
            <p style='color:#64748B; font-size:0.82rem; margin:4px 0 0 0;'>Leak-free pipeline with smoothed class weights.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_x2:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color:#64748B; font-size:0.8rem; font-weight:600; margin:0;'>SIGNALS ANALYZED</p>
            <h3 style='color:#0F172A; margin:4px 0 0 0; font-weight:700;'>{total_features_count:,} Features</h3>
            <p style='color:#64748B; font-size:0.82rem; margin:4px 0 0 0;'>Combines TF-IDF n-grams, ticket metadata & urgency signals.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_x3:
        st.markdown("""
        <div class='metric-card'>
            <p style='color:#64748B; font-size:0.8rem; font-weight:600; margin:0;'>IMBALANCE STRATEGY</p>
            <h3 style='color:#0284C7; margin:4px 0 0 0; font-weight:700;'>Smoothed Weighting</h3>
            <p style='color:#64748B; font-size:0.82rem; margin:4px 0 0 0;'>Protects rare Urgent tickets without over-flagging.</p>
        </div>
        """, unsafe_allow_html=True)

    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        top_n = st.selectbox("Number of Factors to Display", [10, 15, 20], index=1)
    with col_f2:
        feature_filter = st.selectbox(
            "Filter Factors by Category", 
            [
                "All Factors",
                "Metadata Only (Channel, Tier, Platform, Product, Issue)",
                "Keywords Only (Text Phrases)",
                "Numerical Signals Only (Length, CAPS, Urgency Counts)"
            ]
        )
    
    fi_df = pd.DataFrame({
        'Raw_Feature': all_feature_names,
        'Formatted_Feature': [format_feature_name(f) for f in all_feature_names],
        'Importance': importances
    })

    if feature_filter == "Metadata Only (Channel, Tier, Platform, Product, Issue)":
        fi_df = fi_df[fi_df['Formatted_Feature'].str.contains("Product Area|Issue Type|Customer Tier|Channel|Platform")]
    elif feature_filter == "Keywords Only (Text Phrases)":
        fi_df = fi_df[fi_df['Formatted_Feature'].str.contains("Word Keyword")]
    elif feature_filter == "Numerical Signals Only (Length, CAPS, Urgency Counts)":
        fi_df = fi_df[fi_df['Formatted_Feature'].str.contains("Numerical Signal")]

    fi_df = fi_df.sort_values('Importance', ascending=False).head(top_n).sort_values('Importance', ascending=True)

    fig_fi = px.bar(
        fi_df, y='Formatted_Feature', x='Importance', orientation='h',
        color='Importance',
        color_continuous_scale=['#BAE6FD', '#0284C7', '#0F172A'],
        text_auto='.3f'
    )
    
    fig_fi.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#0F172A', size=13),
        xaxis=dict(title="Factor Importance Weight (Higher Value = Stronger Decision Impact)", showgrid=True, gridcolor='#E2E8F0'),
        yaxis=dict(title="", showgrid=False),
        coloraxis_showscale=False,
        margin=dict(l=20, r=20, t=30, b=20),
        height=520
    )
    fig_fi.update_traces(
        textposition='outside',
        hovertemplate="<b>Decision Factor:</b> %{y}<br><b>Importance Weight:</b> %{x:.4f}<extra></extra>"
    )
    
    st.markdown(f"<h3 style='color:#0F172A; font-weight:600;'>Top {top_n} Factors Influencing AI Predictions</h3>", unsafe_allow_html=True)
    st.plotly_chart(fig_fi, use_container_width=True)

    with st.expander("Learn How the AI Model Evaluates Tickets (Plain-English Summary)"):
        st.markdown("""
        #### 1. Gradient Boosted Decision Trees & Imbalance Calibration
        * **Smoothed Class Weighting:** Because `Urgent` incidents make up a small fraction of incoming support volume, the classifier applies square-root balanced sample weights (`weight^0.5`) during training—boosting recall on critical issues without flooding agents with false alarms.

        #### 2. Customer Tier, Product Area & Issue Type
        * **Business Context:** Enterprise-tier accounts, security concerns, and core authentication/billing modules carry stronger SLA sensitivity than routine account or reporting requests.

        #### 3. Text, Capitalization & Urgency Signal Analysis (NLP)
        * **Trigger Words & Formatting Intensity:** Phrases like `"crash"`, `"database down"`, `"security breach"`, `"production"`, or `"sev1"`—combined with exclamation counts (`!`) and uppercase capitalization ratios—push predictions toward **URGENT** or **HIGH** priority queues.
        * **Standard Requests:** Routine inquiries such as `"billing address"`, `"update contact"`, or `"customize dashboard"` are routed to **LOW** or **MEDIUM** queues.
        """)

# ------------------------------------------
# PAGE 4: SINGLE TICKET PREDICTION
# ------------------------------------------
elif nav_option == "Single Ticket Prediction":
    st.markdown("<h1 style='color:#0F172A; font-weight:700;'>Predict Ticket Priority & Auto-Route</h1>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        initial_message = st.text_area("Issue Details / Narrative", height=220, placeholder="Enter ticket description...")
        if initial_message.strip():
            st.markdown("<strong>Detected Trigger Keywords:</strong>", unsafe_allow_html=True)
            st.markdown(highlight_keywords_in_text(initial_message), unsafe_allow_html=True)
        
    with col2:
        product_area = st.selectbox("Product Area", ['authentication', 'billing', 'api_integration', 'data_export', 'reporting', 'mobile_app'])
        issue_type = st.selectbox("Issue Type", ['security_concern', 'bug', 'account_access', 'performance', 'feature_request'])
        customer_segment = st.selectbox("Customer Segment", ['enterprise', 'small_business', 'individual'])
        channel = st.selectbox("Channel", ['portal', 'email', 'chat', 'in_app', 'phone_transcript', 'web_form'])
        platform = st.selectbox("Platform", ['web', 'windows', 'ios', 'android', 'mac', 'api_client'])

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("RUN PRIORITY PREDICTION"):
        if initial_message.strip():
            prediction, adj_probs, confidence = predict_single_ticket(
                initial_message, product_area, issue_type, customer_segment, channel, platform
            )
            
            st.markdown("---")
            
            sla_info = SLA_MAP.get(prediction, {'time': 'N/A', 'color': '#64748B'})
            target_team = ROUTING_MAP.get(product_area, 'General Support Desk')
            
            if prediction == 'urgent':
                st.markdown("<div class='sla-risk-banner'>SLA AT RISK — URGENT PRIORITY TICKET (RESOLVE WITHIN 2 HOURS)</div>", unsafe_allow_html=True)
                
            res_c1, res_c2, res_c3 = st.columns(3)
            with res_c1:
                st.markdown(f"<div class='metric-card'><h4>PREDICTED PRIORITY</h4><h2 style='color:{sla_info['color']};'>{prediction.upper()}</h2></div>", unsafe_allow_html=True)
            with res_c2:
                st.markdown(f"<div class='metric-card'><h4>ESTIMATED SLA</h4><h2>{sla_info['time']}</h2></div>", unsafe_allow_html=True)
            with res_c3:
                st.markdown(f"<div class='metric-card'><h4>AUTO-ROUTED TEAM</h4><h3 style='color:#0284C7;'>{target_team}</h3></div>", unsafe_allow_html=True)

            st.markdown("### Human Agent Override / Feedback")
            with st.form("feedback_form"):
                corrected = st.selectbox("Correct Priority (if inaccurate)", ['urgent', 'high', 'medium', 'low'], index=['urgent', 'high', 'medium', 'low'].index(prediction))
                notes = st.text_input("Feedback / Reason for Override")
                submit_fb = st.form_submit_button("Submit Agent Feedback")
                if submit_fb:
                    save_feedback(initial_message, prediction, corrected, notes)
                    st.success("Feedback logged to database for continuous model retraining!")