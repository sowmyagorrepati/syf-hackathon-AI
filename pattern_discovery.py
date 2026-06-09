import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from database import get_all_transcripts, get_transcripts_by_filename, get_unique_filenames
from collections import Counter

try:
    from analyzer import CallAnalyzer
except Exception:
    CallAnalyzer = None

PRIMARY_COLOR = "#2596be"
TEXT_COLOR = "#2596be"

def render_custom_css():
    """Render custom CSS"""
    st.markdown(f"""
    <style>
    .pattern-header {{
        color: {TEXT_COLOR};
        font-weight: bold;
        font-size: 24px;
        margin-bottom: 20px;
    }}
    
    .insight-box {{
        background-color: white;
        border: 1px solid #c8e9f4;
        border-left: 5px solid {PRIMARY_COLOR};
        padding: 16px;
        margin: 14px 0;
        border-radius: 8px;
        box-shadow: 0 10px 24px rgba(37,150,190,0.08);
    }}

    [data-testid="stPlotlyChart"] {{
        background: white;
        border: 1px solid #c8e9f4;
        border-radius: 8px;
        padding: 8px;
        box-shadow: 0 10px 24px rgba(37,150,190,0.08);
    }}
    </style>
    """, unsafe_allow_html=True)

def extract_phrase_patterns(transcripts: list) -> dict:
    """Extract common phrase patterns"""
    phrases = Counter()
    
    for transcript in transcripts:
        words = transcript.lower().split()
        for i in range(len(words) - 1):
            phrase = f"{words[i]} {words[i+1]}"
            phrases[phrase] += 1
    
    return dict(phrases.most_common(20))

def extract_word_patterns(transcripts: list) -> dict:
    """Extract common word patterns"""
    words = Counter()
    
    stop_words = {'the', 'a', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 
                  'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 
                  'could', 'should', 'may', 'might', 'must', 'can', 'and', 'or', 
                  'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from',
                  'i', 'me', 'my', 'you', 'your', 'he', 'she', 'it', 'we', 'they'}
    
    for transcript in transcripts:
        transcript_words = [w.lower().strip(',.!?;:') for w in transcript.split()]
        for word in transcript_words:
            if len(word) > 3 and word not in stop_words:
                words[word] += 1
    
    return dict(words.most_common(20))

def identify_complaint_clusters(transcripts: list, n_clusters: int = 5) -> list:
    """Identify complaint clusters using semantic embeddings with TF-IDF fallback."""
    if len(transcripts) < n_clusters:
        n_clusters = len(transcripts)
    
    try:
        sample_transcripts = [t[:1000] for t in transcripts[:100]]

        vectors = None

        if CallAnalyzer is not None:
            try:
                analyzer = CallAnalyzer(use_semantic_intent=True)
                vectors = analyzer.get_embeddings_batch(sample_transcripts)
            except Exception as e:
                print(f"Semantic clustering fallback: {e}")

        if vectors is None:
            vectorizer = TfidfVectorizer(
                max_features=500,
                min_df=1,
                max_df=0.95,
                stop_words="english"
            )
            vectors = vectorizer.fit_transform(sample_transcripts)
        
        if vectors.shape[0] < n_clusters:
            return []
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(vectors)
        
        clusters = {}
        for idx, label in enumerate(kmeans.labels_):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(transcripts[idx][:100])
        
        return [{'cluster_id': k, 'size': len(v), 'samples': v} for k, v in clusters.items()]
    except Exception as e:
        print(f"Clustering error: {e}")
        return []

def identify_risk_signals(transcripts: list) -> dict:
    """Identify risk signals in transcripts"""
    risk_patterns = {
        'Fraud Risk': ['unauthorized', 'stolen', 'hacked', 'fraud', 'suspicious', 'unusual'],
        'Churn Risk': ['closing', 'leaving', 'switch', 'competitor', 'unsatisfied', 'unhappy'],
        'Escalation Risk': ['escalate', 'manager', 'lawyer', 'complaint', 'dispute', 'court'],
        'Compliance Risk': ['regulation', 'compliance', 'violation', 'audit', 'illegal']
    }
    
    risk_scores = {}
    
    for risk_type, keywords in risk_patterns.items():
        count = 0
        for transcript in transcripts:
            transcript_lower = transcript.lower()
            if any(kw in transcript_lower for kw in keywords):
                count += 1
        risk_scores[risk_type] = count
    
    return risk_scores

def identify_emerging_categories(transcripts: list) -> list:
    """Identify emerging new categories based on patterns"""
    category_candidates = Counter()
    
    for keyword, frequency in extract_word_patterns(transcripts[:50]).items():
        category_candidates[keyword] += frequency
    
    return [
        {'category': cat, 'frequency': freq} 
        for cat, freq in category_candidates.most_common(10)
    ]

def show_pattern_discovery():
    """Show pattern discovery page"""
    render_custom_css()
    
    st.markdown(f"""
    <h1 style="color: {TEXT_COLOR}; border-bottom: 3px solid {PRIMARY_COLOR}; padding-bottom: 10px;">
        🔬 Pattern Discovery & Analysis
    </h1>
    """, unsafe_allow_html=True)
    
    
    from database import (
    get_unique_filenames,
    get_transcripts_by_filename,
    get_latest_uploaded_filename
)

    filenames = get_unique_filenames()

    selected_file = st.selectbox(
    "📁 Select File",
    ["All Uploads", "Latest Upload"] + filenames,
    key="pattern_file"
)

    if selected_file == "All Uploads":

      transcripts_data = get_all_transcripts()

    elif selected_file == "Latest Upload":

      latest = get_latest_uploaded_filename()

      transcripts_data = (
         get_transcripts_by_filename(latest)
        if latest else []
    )

    else:
      transcripts_data = get_transcripts_by_filename(
        selected_file
    )
    
    if not transcripts_data:
        st.info("No transcripts available for pattern analysis. Upload transcripts first.")
        return
    
    transcripts = [t['transcript'] for t in transcripts_data]
    
    st.markdown(f"""
    <p style="color: {TEXT_COLOR}; font-weight: bold;">
        Analyzing {len(transcripts)} transcripts for patterns and insights...
    </p>
    """, unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔑 Keywords",
        "📝 Phrases",
        "📊 Semantic Clusters",
        "⚠️ Risk Signals",
        "🆕 New Categories"
    ])
    
    with tab1:
        st.markdown(f"""
        <h3 style="color: {TEXT_COLOR};">Top Keywords Across All Transcripts</h3>
        """, unsafe_allow_html=True)
        
        word_patterns = extract_word_patterns(transcripts)
        
        if word_patterns:
            df_words = pd.DataFrame(list(word_patterns.items()), columns=['Keyword', 'Frequency'])
            df_words = df_words.sort_values('Frequency', ascending=False)
            
            fig = px.bar(
                df_words,
                x='Frequency',
                y='Keyword',
                orientation='h',
                title="Most Common Keywords",
                color_discrete_sequence=[PRIMARY_COLOR]
            )
            
            fig.update_layout(
                height=400,
                showlegend=False,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='white',
                margin=dict(l=150, r=20, t=40, b=20)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"""
            <div class="insight-box">
                <p><strong>💡 Business Insight:</strong></p>
                <p>These keywords represent the most frequently discussed topics in customer conversations. 
                Focus on these areas for process improvements and customer support training.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No keyword patterns found")
    
    with tab2:
        st.markdown(f"""
        <h3 style="color: {TEXT_COLOR};">Emerging Phrase Patterns</h3>
        """, unsafe_allow_html=True)
        
        phrase_patterns = extract_phrase_patterns(transcripts)
        
        if phrase_patterns:
            df_phrases = pd.DataFrame(list(phrase_patterns.items()), columns=['Phrase', 'Frequency'])
            df_phrases = df_phrases.sort_values('Frequency', ascending=False)
            
            fig = px.bar(
                df_phrases,
                x='Frequency',
                y='Phrase',
                orientation='h',
                title="Most Common Phrases",
                color_discrete_sequence=[PRIMARY_COLOR]
            )
            
            fig.update_layout(
                height=400,
                showlegend=False,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='white',
                margin=dict(l=150, r=20, t=40, b=20)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"""
            <div class="insight-box">
                <p><strong>💡 Business Insight:</strong></p>
                <p>These phrase patterns indicate recurring complaint patterns or common requests. 
                Use these to create targeted FAQ sections or improve knowledge bases.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No phrase patterns found")
    
    with tab3:
        st.markdown(f"""
        <h3 style="color: {TEXT_COLOR};">Semantic Complaint Clusters</h3>
        """, unsafe_allow_html=True)
        
        with st.spinner("🔄 Clustering transcripts..."):
            clusters = identify_complaint_clusters(transcripts, n_clusters=5)
        
        if clusters:
            df_clusters = pd.DataFrame([
                {'Cluster': f"Group {c['cluster_id'] + 1}", 'Size': c['size']} 
                for c in clusters
            ])
            
            fig = px.bar(
                df_clusters,
                x='Cluster',
                y='Size',
                title="Semantic Complaint Clusters",
                color_discrete_sequence=[PRIMARY_COLOR],
                labels={'Size': 'Number of Transcripts'}
            )
            
            fig.update_layout(
                height=400,
                showlegend=False,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            for cluster in clusters:
                with st.expander(f"📌 Cluster {cluster['cluster_id'] + 1} - {cluster['size']} transcripts"):
                    st.write("**Sample transcripts:**")
                    for sample in cluster['samples'][:3]:
                        st.caption(sample)
            
            st.markdown(f"""
            <div class="insight-box">
                <p><strong>💡 Business Insight:</strong></p>
                <p>These clusters represent groups of semantically similar customer issues. 
                Each cluster may require different handling strategies or resolutions.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Insufficient transcripts for clustering analysis")
    
    with tab4:
        st.markdown(f"""
        <h3 style="color: {TEXT_COLOR};">Risk Signal Detection</h3>
        """, unsafe_allow_html=True)
        
        with st.spinner("🔄 Analyzing risk signals..."):
            risk_signals = identify_risk_signals(transcripts)
        
        if risk_signals:
            df_risks = pd.DataFrame(list(risk_signals.items()), columns=['Risk Type', 'Count'])
            df_risks = df_risks.sort_values('Count', ascending=True)
            
            fig = px.bar(
                df_risks,
                x='Count',
                y='Risk Type',
                title="Risk Signal Distribution",
                color_discrete_sequence=[PRIMARY_COLOR]
            )
            
            fig.update_layout(
                height=300,
                showlegend=False,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='white',
                margin=dict(l=150, r=20, t=40, b=20)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("🚨 Fraud Risk", risk_signals.get('Fraud Risk', 0))
            with col2:
                st.metric("📊 Churn Risk", risk_signals.get('Churn Risk', 0))
            with col3:
                st.metric("⬆️ Escalation Risk", risk_signals.get('Escalation Risk', 0))
            with col4:
                st.metric("⚖️ Compliance Risk", risk_signals.get('Compliance Risk', 0))
            
            st.markdown(f"""
            <div class="insight-box">
                <p><strong>💡 Business Insight:</strong></p>
                <p>Risk signals help identify high-priority conversations that need immediate attention. 
                High fraud risk cases should be escalated to compliance teams.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tab5:
        st.markdown(f"""
        <h3 style="color: {TEXT_COLOR};">Potential New Intent Categories</h3>
        """, unsafe_allow_html=True)
        
        with st.spinner("🔄 Analyzing emerging patterns..."):
            emerging = identify_emerging_categories(transcripts)
        
        if emerging:
            df_emerging = pd.DataFrame(emerging)
            df_emerging = df_emerging.head(10)
            
            fig = px.bar(
                df_emerging,
                x='frequency',
                y='category',
                orientation='h',
                title="Emerging Intent Categories",
                color_discrete_sequence=[PRIMARY_COLOR],
                labels={'frequency': 'Frequency', 'category': 'Emerging Category'}
            )
            
            fig.update_layout(
                height=400,
                showlegend=False,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='white',
                margin=dict(l=150, r=20, t=40, b=20)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"""
            <div class="insight-box">
                <p><strong>💡 Business Insight:</strong></p>
                <p>These emerging patterns suggest new customer intent categories that might not be 
                covered by current classification models. Consider adding these as new categories.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No emerging categories detected")
