import streamlit as st
import pandas as pd
import base64
from datetime import datetime
import sys

from database import init_database, save_upload, save_transcript, get_all_transcripts
from analyzer import CallAnalyzer
from utils import (
    generate_batch_id, read_file, export_to_excel, 
    format_dataframe_for_display, validate_transcript
)
from dashboard import show_dashboard
from history import show_history_page
from review_queue import show_review_page
from pattern_discovery import show_pattern_discovery

PRIMARY_COLOR = "#2596be"
TEXT_COLOR = "#2596be"

CALL_ID_COLUMN_NAMES = {"call_id", "call id", "callid", "call-id", "id"}

st.set_page_config(
    page_title="CallSense AI - Customer Conversation Analytics",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded"
)

def render_custom_css():
    st.markdown(f"""
    <style>
    :root {{
        --brand: {PRIMARY_COLOR};
        --brand-dark: #1f7f9f;
        --brand-soft: #e9f6fb;
        --brand-border: #c8e9f4;
        --ink: #1f2933;
        --muted: #667085;
        --surface: #ffffff;
        --page: #f3f9fc;
    }}

    html, body, [data-testid="stAppViewContainer"] {{
        background: var(--page);
        color: var(--ink);
    }}

    .main {{
        background:
            linear-gradient(180deg, #ffffff 0%, var(--page) 260px),
            var(--page);
    }}

    .block-container {{
        max-width: 1220px;
        margin: auto;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid var(--brand-border);
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 12px 30px rgba(37, 150, 190, 0.08);
    }}

    [data-testid="stMetric"] {{
        background: var(--surface);
        border: 1px solid var(--brand-border);
        border-top: 4px solid var(--brand);
        border-radius: 8px;
        padding: 16px 18px;
        box-shadow: 0 10px 24px rgba(37, 150, 190, 0.10);
        min-height: 108px;
    }}

    [data-testid="stMetricLabel"] {{
        color: var(--muted);
        font-weight: 700;
    }}

    [data-testid="stMetricValue"] {{
        color: var(--brand) !important;
        font-weight: 800;
    }}

    h1, h2, h3 {{
        color: var(--brand);
        letter-spacing: 0;
    }}

    h1 {{
        background: var(--surface);
        border: 1px solid var(--brand-border);
        border-left: 6px solid var(--brand);
        border-radius: 8px;
        padding: 18px 22px !important;
        box-shadow: 0 12px 30px rgba(37, 150, 190, 0.08);
    }}

    .stDownloadButton button {{
        width: 100%;
    }}

    .stButton button {{
        width: 100%;
        border-radius: 8px;
        border: 1px solid var(--brand);
        color: var(--brand);
        background: #ffffff;
        font-weight: 700;
        transition: all 0.15s ease;
    }}

    .stButton button:hover {{
        border-color: var(--brand-dark);
        color: #ffffff;
        background: var(--brand);
        box-shadow: 0 8px 18px rgba(37, 150, 190, 0.24);
    }}

    .stButton button[kind="primary"], .stDownloadButton button {{
        background: var(--brand);
        border: 1px solid var(--brand);
        color: #ffffff;
        border-radius: 8px;
        font-weight: 800;
    }}

    .stButton button[kind="primary"]:hover,
    .stDownloadButton button:hover {{
        background: var(--brand-dark);
        border-color: var(--brand-dark);
        color: #ffffff;
    }}

    .download-link {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 100%;
        min-height: 42px;
        padding: 0.5rem 0.75rem;
        border-radius: 8px;
        border: 1px solid var(--brand);
        background: var(--brand);
        color: #ffffff !important;
        font-weight: 800;
        text-decoration: none !important;
        box-sizing: border-box;
    }}

    .download-link:hover {{
        background: var(--brand-dark);
        border-color: var(--brand-dark);
        color: #ffffff !important;
    }}

    .stSidebar {{
        background: #ffffff;
        border-right: 1px solid var(--brand-border);
        box-shadow: 8px 0 28px rgba(37, 150, 190, 0.08);
    }}

    [data-testid="stSidebar"] > div {{
        background: #ffffff;
    }}

    [data-testid="stSidebar"] h2 {{
        color: var(--brand) !important;
        border-bottom: 2px solid var(--brand-border) !important;
        padding-bottom: 12px;
    }}

    [data-testid="stSidebar"] p {{
        color: var(--muted) !important;
    }}

    [data-testid="stRadio"] label {{
        color: var(--ink);
    }}

    [data-testid="stRadio"] div[role="radiogroup"] label {{
        background: #ffffff;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 6px 8px;
    }}

    [data-testid="stSelectbox"] > div,
    [data-testid="stFileUploader"] section {{
        border-color: var(--brand-border);
        border-radius: 8px;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        border-bottom: 1px solid var(--brand-border);
    }}

    .stTabs [data-baseweb="tab"] {{
        background: #ffffff;
        border: 1px solid var(--brand-border);
        border-bottom: none;
        border-radius: 8px 8px 0 0;
        color: var(--brand);
        font-weight: 700;
        padding: 10px 14px;
    }}

    .stTabs [aria-selected="true"] {{
        background: var(--brand);
        color: #ffffff;
    }}

    .sidebar-title {{
        color: var(--brand);
        font-weight: bold;
        font-size: 20px;
        margin-bottom: 20px;
        padding-bottom: 10px;
        border-bottom: 2px solid var(--brand);
    }}

    .page-title {{
        color: var(--brand);
        border-bottom: 3px solid var(--brand);
        padding-bottom: 10px;
    }}

    .upload-section {{
        background: #ffffff;
        border: 2px dashed var(--brand);
        border-radius: 8px;
        padding: 22px;
        margin: 20px 0;
        box-shadow: 0 12px 30px rgba(37, 150, 190, 0.10);
    }}

    .result-card {{
        background: #ffffff;
        border: 1px solid var(--brand-border);
        border-left: 5px solid var(--brand);
        padding: 15px;
        margin: 10px 0;
        border-radius: 8px;
        box-shadow: 0 10px 24px rgba(37, 150, 190, 0.10);
    }}

    .page-subtitle {{
        color: var(--muted);
        font-size: 16px;
        margin: -4px 0 18px 4px;
    }}

    .stAlert {{
        border-radius: 8px;
    }}

    hr {{
        border-color: var(--brand-border);
    }}

    </style>
    """, unsafe_allow_html=True)
def initialize_session_state():
    """Initialize session state variables"""
    if 'page' not in st.session_state:
        st.session_state['page'] = 'upload'
    if 'analyzer' not in st.session_state:
        st.session_state['analyzer'] = None
    if 'view_batch_id' not in st.session_state:
        st.session_state['view_batch_id'] = None
    if 'last_analysis_export' not in st.session_state:
        st.session_state['last_analysis_export'] = None

@st.cache_resource(show_spinner=False)
def get_analyzer():
    """Reuse the lightweight analyzer across Streamlit reruns."""
    return CallAnalyzer()

def find_call_id_column(df: pd.DataFrame):
    for column in df.columns:
        normalized = str(column).strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in {"call_id", "callid", "id"}:
            return column
    return None

def render_download_link(label, data, file_name, mime):
    if isinstance(data, str):
        data = data.encode("utf-8")

    encoded_data = base64.b64encode(data).decode("utf-8")
    st.markdown(
        f"""
        <a class="download-link"
           href="data:{mime};base64,{encoded_data}"
           download="{file_name}">
            {label}
        </a>
        """,
        unsafe_allow_html=True
    )

def show_upload_page():
    """Show upload and analysis page"""
    st.markdown(f"""
    <h1 style="color: {TEXT_COLOR}; border-bottom: 3px solid {PRIMARY_COLOR}; padding-bottom: 10px;">
        📤 Upload & Analyze Transcripts
    </h1>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <p class="page-subtitle">
    Upload customer call transcripts in CSV, XLSX, or TXT format for semantic AI analysis.
    </p>
    """, unsafe_allow_html=True)
    
    left, center, right = st.columns([1, 3, 1])

    with center:

        st.markdown(f"""
        <div class="upload-section">
            <p style="color:{TEXT_COLOR}; font-weight:bold; font-size:16px;">
                Supported Formats: CSV, XLSX, TXT
            </p>
            <p style="color:#666;">
                For CSV/XLSX, include a column named 'transcript' or 'text'
                with the conversation data.
            </p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["csv", "xlsx", "txt"],
            help="Upload transcript file"
        )

        if st.button("💡 Sample Format", use_container_width=True):

            st.info("""
    **CSV Format**

    transcript
    Customer: Hi, I want to close my account

    Agent: Sure, let me help...


    **TXT Format**

    Customer: Hi, I want to close my account

    Agent: Sure, let me help...

    ---
    Next transcript
            """)
    
    if uploaded_file is not None:
        st.divider()
        
        filename = uploaded_file.name
        original_df, transcripts, success = read_file(uploaded_file)
        
        if not success or not transcripts:
            st.error("❌ Failed to read file. Please check the format.")
            return
        
        st.success(f"✅ Read {len(transcripts)} transcripts from {filename}")
        call_id_col = find_call_id_column(original_df)
        
        valid_transcripts = []
        valid_row_indices = []

        for row_idx, t in enumerate(transcripts):

            text = str(t).strip()

            if text.lower() in ["nan", "none", "null"]:
                continue

            if text == "":
                continue

            valid_transcripts.append(text)
            valid_row_indices.append(row_idx)
        
        if len(valid_transcripts) == 0:
            st.error("❌ No valid transcripts found. All transcripts must be at least 10 characters.")
            return
        
        if len(valid_transcripts) < len(transcripts):
            st.warning(f"⚠️ Filtered {len(transcripts) - len(valid_transcripts)} invalid transcripts. Processing {len(valid_transcripts)} valid ones.")
        
        st.divider()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Valid Transcripts", len(valid_transcripts))
        
        with col2:
            st.metric("Skipped", len(transcripts) - len(valid_transcripts))
        
        with col3:
            if st.button(
                "▶️ Start Analysis",
                use_container_width=True,
                type="primary"
            ):
                st.session_state["run_analysis_full_width"] = True
                st.rerun()

                analysis_inputs = []

                for output_idx, row_idx in enumerate(valid_row_indices):

                    row = original_df.iloc[row_idx]

                    duration = str(row.get("call_duration", "")).strip()
                    agent_words = str(row.get("combined_agent_words", "")).strip()
                    customer_words = str(row.get("combined_customer_words", "")).strip()

                    if duration or agent_words or customer_words:
                        analysis_text = "\n".join(
                            part for part in [
                                f"Call Duration: {duration}" if duration else "",
                                f"Agent: {agent_words}" if agent_words else "",
                                f"Customer: {customer_words}" if customer_words else "",
                            ]
                            if part
                        )
                    else:
                        analysis_text = valid_transcripts[output_idx]

                    analysis_inputs.append(
                        analysis_text
                    )

                analyze_transcripts(
                    filename,
                    analysis_inputs,
                    original_df.iloc[valid_row_indices].reset_index(drop=True),
                    call_id_col
                )

        if st.session_state.pop("run_analysis_full_width", False):

            analysis_inputs = []

            for output_idx, row_idx in enumerate(valid_row_indices):

                row = original_df.iloc[row_idx]

                duration = str(row.get("call_duration", "")).strip()
                agent_words = str(row.get("combined_agent_words", "")).strip()
                customer_words = str(row.get("combined_customer_words", "")).strip()

                if duration or agent_words or customer_words:
                    analysis_text = "\n".join(
                        part for part in [
                            f"Call Duration: {duration}" if duration else "",
                            f"Agent: {agent_words}" if agent_words else "",
                            f"Customer: {customer_words}" if customer_words else "",
                        ]
                        if part
                    )
                else:
                    analysis_text = valid_transcripts[output_idx]

                analysis_inputs.append(
                    analysis_text
                )

            analyze_transcripts(
                filename,
                analysis_inputs,
                original_df.iloc[valid_row_indices].reset_index(drop=True),
                call_id_col
            )
        elif st.session_state.get("last_analysis_export"):
            render_saved_export_buttons()

def render_saved_export_buttons():
    """Render download buttons for the last completed analysis after reruns."""
    export = st.session_state.get("last_analysis_export")

    if not export:
        return

    st.divider()
    st.markdown(
        f"""
        <h3 style="color:{TEXT_COLOR}; text-align:center;">
            Download Last Analysis
        </h3>
        """,
        unsafe_allow_html=True
    )

    button_left, button1, button2, button_right = st.columns([1, 2, 2, 1])

    with button1:
        render_download_link(
            "Download Excel",
            export["excel_data"],
            f"analysis_report_{export['batch_id']}.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    with button2:
        render_download_link(
            "Download CSV",
            export["csv_data"],
            f"analysis_report_{export['batch_id']}.csv",
            "text/csv"
        )

def analyze_transcripts(
    filename: str,
    transcripts: list,
    original_df,
    call_id_col=None
):
    """Analyze transcripts"""
    batch_id = generate_batch_id()
    
    main_container = st.container()
    
    total = len(transcripts)
    results = []
    
    print(f"\n{'='*60}")
    print(f"BATCH PROCESSING STARTED")
    print(f"Batch ID: {batch_id}")
    print(f"Filename: {filename}")
    print(f"Total Transcripts: {total}")
    print(f"{'='*60}\n")
    
    with main_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
    
    analyzer = get_analyzer()
    
    for idx, transcript in enumerate(transcripts, 1):
        print(f"[1/6] Processing Transcript {idx}")
        
        try:
            analysis = analyzer.analyze_transcript(transcript)
            
            print(f"[2/6] Intent Classified")
            print(f"Intent: {analysis['category']}")
            print(f"Confidence: {analysis['intent_confidence']:.2f}%")
            
            print(f"[3/6] Root Cause Identified")
            print(f"Reason: {analysis['root_cause']}")
            
            print(f"[4/6] Sentiment Analysis Complete")
            print(f"Sentiment: {analysis['sentiment']}")
            
            print(f"[5/6] Summary Generated")
            print(f"Summary: {analysis['summary'][:100]}")
            
            print(f"[6/6] Pattern Extraction Complete")
            print(f"Keywords: {', '.join(analysis['keywords'])}")
            print("")
            
            original_row = original_df.iloc[idx - 1] if idx - 1 < len(original_df) else {}
            call_id = ""

            if call_id_col is not None and call_id_col in original_df.columns:
                raw_call_id = original_row.get(call_id_col, "")
                call_id = "" if pd.isna(raw_call_id) else str(raw_call_id).strip()

            result = {
    "call_id": call_id,

    "transcript": transcript,

    "category": analysis["category"],

    "call_type": analysis["call_type"],

    "root_cause": analysis["root_cause"],

    "sentiment": analysis["sentiment"],

    "summary": analysis["summary"],

    "confidence_score": analysis["confidence_score"],

    "review_required": analysis["review_required"]
}
            results.append(result)
            
            save_transcript(
                batch_id=batch_id,
                filename=filename,
                call_id=call_id,
                transcript=transcript,
                category=analysis['category'],
                call_type=analysis['call_type'],
                root_cause=analysis['root_cause'],
                sentiment=analysis['sentiment'],
                summary=analysis['summary'],
                confidence_score=analysis['confidence_score'],
                review_required=analysis['review_required']
            )
            
            progress = idx / total
            progress_bar.progress(progress)
            
            with status_text:
                st.write(f"Processing transcript {idx}/{total} ({progress*100:.0f}%)")
        
        except Exception as e:
            print(f"Error processing transcript {idx}: {e}")
            st.error(f"Error processing transcript {idx}: {e}")
            continue
    
    save_upload(batch_id, filename, len(results))
    
    print("="*60)
    print("UPLOAD COMPLETED")
    print(f"Total Transcripts: {len(results)}")
    review_count = sum(1 for r in results if r['review_required'])
    print(f"Review Queue: {review_count}")
    print("="*60 + "\n")
    
    with main_container:

        st.markdown("<br>", unsafe_allow_html=True)

        complete_left, complete_center, complete_right = st.columns([1, 10, 1])

        with complete_center:
            st.markdown(f"""
            <div style="
                background:white;
                padding:25px;
                border:1px solid #c8e9f4;
                border-left:5px solid {PRIMARY_COLOR};
                border-radius:8px;
                box-shadow:0 12px 30px rgba(37,150,190,0.10);
                margin-top:20px;
            ">
                <h2 style="color:{TEXT_COLOR}; text-align:center;">
                    ✅ Analysis Complete!
                </h2>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        metric_left, metric1, metric2, metric3, metric_right = st.columns([1, 2, 2, 2, 1])

        with metric1:
            st.metric("Processed", len(results))

        with metric2:
            review_count = sum(
                1 for r in results
                if r["review_required"]
            )
            st.metric("Review Queue", review_count)

        with metric3:
            avg_confidence = sum(r["confidence_score"] for r in results) / len(results) if results else 0
            st.metric(
                "Avg Confidence",
                f"{avg_confidence:.1f}%"
            )

        st.divider()

        analysis_df = pd.DataFrame(results)
        analysis_df = analysis_df.rename(
            columns={
                "category": "Intent Category",
                "call_type": "Call Type",
                "root_cause": "Root Cause",
                "sentiment": "Sentiment",
                "summary": "Summary",
                "confidence_score": "Confidence %",
                "review_required": "Review Required"
            }
        )

        export_df = pd.concat(
            [
                original_df.reset_index(drop=True),
                analysis_df[
                    [
                        "Intent Category",
                        "Call Type",
                        "Root Cause",
                        "Sentiment",
                        "Summary",
                        "Confidence %",
                        "Review Required"
                    ]
                ].reset_index(drop=True)
            ],
            axis=1
        )

        excel_data = export_to_excel(export_df)
        csv_data = export_df.to_csv(index=False)

        if not excel_data:
            st.error("Excel export failed. Please check that openpyxl is installed.")
            return

        st.session_state["last_analysis_export"] = {
            "batch_id": batch_id,
            "excel_data": excel_data,
            "csv_data": csv_data
        }

        st.markdown(
            f"""
            <h3 style="color:{TEXT_COLOR}; text-align:center;">
                Download Report
            </h3>
            """,
            unsafe_allow_html=True
        )

        top_button_left, top_button1, top_button2, top_button3, top_button_right = st.columns([1, 2, 2, 2, 1])

        with top_button1:
            render_download_link(
                "Download Excel",
                excel_data,
                f"analysis_report_{batch_id}.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

        with top_button2:
            render_download_link(
                "Download CSV",
                csv_data,
                f"analysis_report_{batch_id}.csv",
                "text/csv"
            )

        with top_button3:
            if st.button(
                "Go To Dashboard",
                use_container_width=True
            ):
                st.session_state["page"] = "dashboard"
                st.rerun()

        st.divider()

        st.markdown(
            f"""
            <h3 style="color:{TEXT_COLOR}; text-align:center;">
                Analysis Results
            </h3>
            """,
            unsafe_allow_html=True
        )

        df_display = format_dataframe_for_display(results)

        table_left, table_center, table_right = st.columns([1, 10, 1])

        with table_center:
            st.dataframe(
                df_display,
                use_container_width=True,
                hide_index=True,
                height=400
            )

        st.markdown("<br>", unsafe_allow_html=True)
        return

        analysis_df = pd.DataFrame(results)

        analysis_df = analysis_df.rename(
    columns={
        "category": "Intent Category",
        "call_type": "Call Type",
        "root_cause": "Root Cause",
        "sentiment": "Sentiment",
        "summary": "Summary",
        "confidence_score": "Confidence %",
        "review_required": "Review Required"
    }
)

        export_df = pd.concat(
            [
                original_df.reset_index(drop=True),

                analysis_df[
                    [
                        "Intent Category",
                        "Call Type",
                        "Root Cause",
                        "Sentiment",
                        "Summary",
                        "Confidence %",
                        "Review Required"
                    ]
                ].reset_index(drop=True)
            ],
            axis=1
        )

        excel_data = export_to_excel(export_df)
        csv_data = export_df.to_csv(index=False)

        if not excel_data:
            st.error("Excel export failed. Please check that openpyxl is installed.")
            return

        st.session_state["last_analysis_export"] = {
            "batch_id": batch_id,
            "excel_data": excel_data,
            "csv_data": csv_data
        }

        button_left, button1, button2, button3, button_right = st.columns([1, 2, 2, 2, 1])

        with button1:

            st.download_button(
                label="📥 Download Excel",
                data=excel_data,
                file_name=f"analysis_report_{batch_id}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"excel_download_{batch_id}"
            )

        with button2:

            st.download_button(
                label="📥 Download CSV",
                data=csv_data,
                file_name=f"analysis_report_{batch_id}.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"csv_download_{batch_id}"
            )

        with button3:

            if st.button(
                "📊 Go To Dashboard",
                use_container_width=True
            ):
                st.session_state["page"] = "dashboard"
                st.rerun()

def main():
    """Main app"""
    render_custom_css()
    initialize_session_state()
    
    init_database()
    
    with st.sidebar:
        st.markdown(f"""
        <h2 style="color: {TEXT_COLOR}; border-bottom: 2px solid {TEXT_COLOR}; padding-bottom: 10px;">
            📞 CallSense AI
        </h2>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <p style="color: #666; font-size: 14px; margin-bottom: 20px;">
        Semantic Customer Conversation Analytics Platform
        </p>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        page = st.radio(
            "Navigation",
            ["Upload & Analyze", "Dashboard", "Pattern Discovery", "Review Queue", "History"],
            label_visibility="collapsed"
        )
        
        page_map = {
            "Upload & Analyze": "upload",
            "Dashboard": "dashboard",
            "Pattern Discovery": "patterns",
            "Review Queue": "review",
            "History": "history"
        }
        
        st.session_state['page'] = page_map[page]
        
        st.divider()
        
        st.markdown(f"""
        <p style="color: #999; font-size: 12px; margin-top: 30px;">
        <strong>Models:</strong><br>
        • Intent: MiniLM semantic similarity<br>
        • Sentiment: FinBERT with scorer fallback<br>
        • Root cause: MiniLM semantic matching<br>
        • Summary: Extractive summary<br>
        • Clustering: semantic embeddings with TF-IDF fallback
        </p>
        """, unsafe_allow_html=True)
    
    if st.session_state['page'] == 'upload':
        show_upload_page()
    elif st.session_state['page'] == 'dashboard':
        show_dashboard()
    elif st.session_state['page'] == 'patterns':
        show_pattern_discovery()
    elif st.session_state['page'] == 'review':
        show_review_page()
    elif st.session_state['page'] == 'history':
        show_history_page()

if __name__ == "__main__":
    main()
