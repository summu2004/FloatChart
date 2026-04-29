"""
╔══════════════════════════════════════════════════════════════════════╗
║   ARGO Ocean Intelligence — RAG Chatbot                              ║
║   Indian Ocean ARGO Float Data 1999–2026                             ║
║   DuckDB (SQL) + FAISS (Vector) + Groq LLaMA 3.3 70B                ║
╚══════════════════════════════════════════════════════════════════════╝
Run:  streamlit run ocean_chat.py
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import duckdb
import streamlit as st
from datetime import datetime
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from core.rag_pipeline   import (build_vector_index, retrieve_context,
                                  generate_sql_with_rag, generate_scientific_response,
                                  classify_intent, client as groq_client)
from core.visualizations import render_all
from core.exports        import to_csv, to_ascii, to_netcdf

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="ARGO Ocean Intelligence",
    layout="wide",
    page_icon="🌊",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS — Deep-sea bioluminescence aesthetic
# Teal glows on near-black deep ocean background, DM Mono typeface
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Outfit:wght@300;400;600;800&display=swap');

*, html, body { box-sizing: border-box; }

html, body, [class*="css"], .stApp {
    font-family: 'Outfit', sans-serif;
    background: #030b17;
    color: #b8c8e0;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 40% at 50% -10%, rgba(0,180,160,0.07) 0%, transparent 70%),
        radial-gradient(ellipse 60% 30% at 80% 80%, rgba(0,80,160,0.05) 0%, transparent 70%),
        #030b17;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: rgba(2,8,18,0.97) !important;
    border-right: 1px solid rgba(0,220,200,0.1) !important;
}
section[data-testid="stSidebar"] * { font-family: 'DM Mono', monospace !important; }

/* ── Main scrollable area ── */
.main .block-container { padding-top: 1rem; padding-bottom: 3rem; max-width: 1280px; }

/* ── Chat bubbles ── */
.msg-user {
    background: linear-gradient(135deg, #0a1c30, #0d2440);
    border: 1px solid rgba(0,140,220,0.25);
    border-radius: 16px 16px 4px 16px;
    padding: 12px 16px;
    margin: 6px 0 6px 15%;
    font-size: 0.93rem;
    color: #ddeeff;
    position: relative;
    box-shadow: 0 2px 12px rgba(0,140,220,0.1);
}
.msg-ai {
    background: linear-gradient(135deg, #061120, #091a2e);
    border: 1px solid rgba(0,220,200,0.18);
    border-radius: 16px 16px 16px 4px;
    padding: 14px 18px;
    margin: 6px 15% 6px 0;
    font-size: 0.93rem;
    color: #c5d8ee;
    box-shadow: 0 2px 12px rgba(0,220,200,0.06);
}
.msg-user::before { content:"👤"; position:absolute; right:-30px; top:10px; font-size:1.1rem; }
.msg-ai::before   { content:"🌊"; position:absolute; left:-30px;  top:10px; font-size:1.1rem; }

/* ── Metric tiles ── */
.tile {
    background: linear-gradient(135deg, rgba(0,220,200,0.05), rgba(0,100,180,0.05));
    border: 1px solid rgba(0,220,200,0.15);
    border-radius: 10px;
    padding: 14px 10px 10px;
    text-align: center;
}
.tile-val   { font-family:'DM Mono',monospace; font-size:1.5rem; font-weight:500; color:#00e5c8; line-height:1; }
.tile-label { font-size:0.68rem; letter-spacing:1.5px; text-transform:uppercase; color:#5a7a9a; margin-top:5px; }

/* ── Chip buttons ── */
.chip {
    display:inline-block;
    background:rgba(0,220,200,0.07);
    border:1px solid rgba(0,220,200,0.2);
    border-radius:20px;
    padding:5px 12px;
    margin:3px;
    font-size:0.75rem;
    color:#00e5c8;
    font-family:'DM Mono',monospace;
    cursor:pointer;
    white-space:nowrap;
}

/* ── Section headers ── */
.sec-head {
    font-family:'DM Mono',monospace;
    font-size:0.72rem;
    letter-spacing:2.5px;
    text-transform:uppercase;
    color:#3a5a7a;
    margin: 18px 0 8px;
    padding-bottom:4px;
    border-bottom:1px solid rgba(0,220,200,0.08);
}

/* ── SQL box ── */
.sql-box {
    background:#040f1c;
    border:1px solid rgba(0,220,200,0.15);
    border-radius:8px;
    padding:12px 16px;
    font-family:'DM Mono',monospace;
    font-size:0.78rem;
    color:#5dfc8d;
    white-space:pre-wrap;
    word-break:break-all;
}

/* ── Status badge ── */
.badge {
    display:inline-block;
    padding:2px 8px;
    border-radius:12px;
    font-size:0.68rem;
    font-family:'DM Mono',monospace;
    letter-spacing:1px;
}
.badge-ok  { background:rgba(0,220,200,0.12); color:#00e5c8; border:1px solid rgba(0,220,200,0.25); }
.badge-err { background:rgba(255,80,80,0.12); color:#ff7070; border:1px solid rgba(255,80,80,0.25); }

/* ── Inputs ── */
.stTextInput>div>div>input,
.stTextArea textarea {
    background:#040f1c !important;
    border:1px solid rgba(0,220,200,0.25) !important;
    border-radius:10px !important;
    color:#ddeeff !important;
    font-family:'Outfit',sans-serif !important;
    font-size:0.92rem !important;
}
.stTextInput>div>div>input:focus,
.stTextArea textarea:focus {
    border-color:rgba(0,220,200,0.6) !important;
    box-shadow:0 0 0 2px rgba(0,220,200,0.1) !important;
}

/* ── Buttons ── */
.stButton>button {
    background:linear-gradient(135deg,rgba(0,220,200,0.1),rgba(0,100,180,0.1)) !important;
    border:1px solid rgba(0,220,200,0.3) !important;
    color:#00e5c8 !important;
    border-radius:8px !important;
    font-family:'DM Mono',monospace !important;
    font-size:0.82rem !important;
    transition:all 0.25s !important;
}
.stButton>button:hover {
    border-color:rgba(0,220,200,0.7) !important;
    box-shadow:0 0 14px rgba(0,220,200,0.2) !important;
    transform:translateY(-1px) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background:rgba(2,8,18,0.6) !important;
    border-radius:10px !important;
    gap:3px; padding:3px;
}
.stTabs [data-baseweb="tab"] {
    color:#4a6a8a !important;
    font-family:'DM Mono',monospace !important;
    font-size:0.78rem !important;
    border-radius:7px !important;
}
.stTabs [aria-selected="true"] {
    color:#00e5c8 !important;
    background:rgba(0,220,200,0.1) !important;
}

/* ── DataFrame ── */
.stDataFrame { border-radius:10px !important; border:1px solid rgba(0,220,200,0.1) !important; }

/* ── Glow separator ── */
hr { border:none; height:1px;
     background:linear-gradient(90deg,transparent,rgba(0,220,200,0.2),transparent);
     margin:14px 0; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width:5px; height:5px; }
::-webkit-scrollbar-track { background:#030b17; }
::-webkit-scrollbar-thumb { background:rgba(0,220,200,0.2); border-radius:3px; }
::-webkit-scrollbar-thumb:hover { background:rgba(0,220,200,0.4); }

/* ── Spinner ── */
.stSpinner>div { border-top-color:#00e5c8 !important; }

/* ── Expandar ── */
.streamlit-expanderHeader {
    font-family:'DM Mono',monospace !important;
    font-size:0.78rem !important;
    color:#3a7a6a !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# INIT
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Connecting to ARGO database...")
def get_db():
    return duckdb.connect("argo_full.db", read_only=True)

@st.cache_resource(show_spinner="Loading vector index (RAG)...")
def get_rag_index():
    return build_vector_index()

db          = get_db()
faiss_index, faiss_docs = get_rag_index()

if "messages"   not in st.session_state: st.session_state.messages   = []
if "query_log"  not in st.session_state: st.session_state.query_log  = []
if "last_df"    not in st.session_state: st.session_state.last_df    = None
if "quick_fire" not in st.session_state: st.session_state.quick_fire = None


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("<div class='sec-head'>Database Status</div>", unsafe_allow_html=True)

    try:
        db_stats = db.execute("""
            SELECT COUNT(*) as total,
                   COUNT(DISTINCT float_id) as floats,
                   COUNT(DISTINCT year) as years,
                   MIN(year) as from_year,
                   MAX(year) as to_year
            FROM argo_full
        """).fetchone()
        total, n_floats, n_years, y_min, y_max = db_stats

        st.markdown(f"""
        <div class='tile' style='margin-bottom:8px'>
            <div class='tile-val'>{total:,}</div>
            <div class='tile-label'>Observations</div>
        </div>
        <div class='tile' style='margin-bottom:8px'>
            <div class='tile-val'>{n_floats:,}</div>
            <div class='tile-label'>ARGO Floats</div>
        </div>
        <div class='tile' style='margin-bottom:8px'>
            <div class='tile-val'>{y_min}–{y_max}</div>
            <div class='tile-label'>Year Coverage</div>
        </div>
        <div class='tile'>
            <div class='tile-val'>{"✓" if faiss_index else "✗"}</div>
            <div class='tile-label'>Vector Index (RAG)</div>
        </div>
        """, unsafe_allow_html=True)
    except Exception as e:
        st.error(f"DB Error: {e}")

    st.markdown("<div class='sec-head'>Query Settings</div>", unsafe_allow_html=True)
    max_rows  = st.slider("Max rows", 500, 10000, 3000, 500)
    show_sql  = st.toggle("Show generated SQL", value=False)
    qual_only = st.toggle("Good quality only (QC=1)", value=True)

    st.markdown("<div class='sec-head'>Example Queries</div>", unsafe_allow_html=True)
    examples = [
        "Show salinity profiles near the equator in March 2023",
        "Compare BGC parameters in Arabian Sea last 6 months",
        "Nearest ARGO floats to 10°N 65°E",
        "Temperature trend 2015–2022 Indian Ocean",
        "Depth profile for oxygen and chlorophyll",
        "Float trajectories 2020",
        "Surface temperature heatmap 2023",
        "Which year had the highest average salinity?",
        "T-S diagram for Bay of Bengal 2019",
        "Show all floats 2022 on map",
    ]
    for ex in examples:
        if st.button(f"▷ {ex}", key=f"ex_{ex[:20]}", use_container_width=True):
            st.session_state.quick_fire = ex

    st.markdown("<div class='sec-head'>Session</div>", unsafe_allow_html=True)
    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.query_log = []
        st.session_state.last_df = None
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════

col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.markdown("<div style='font-size:3rem;padding-top:8px'>🌊</div>", unsafe_allow_html=True)
with col_title:
    st.markdown("""
    <div style='padding-top:6px'>
        <div style='font-family:Outfit,sans-serif;font-size:1.8rem;font-weight:800;
                    background:linear-gradient(90deg,#00e5c8,#4ab8ff,#00e5c8);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    letter-spacing:-0.5px;line-height:1.1'>
            ARGO Ocean Intelligence
        </div>
        <div style='font-family:DM Mono,monospace;font-size:0.72rem;
                    letter-spacing:2.5px;color:#2a5a7a;margin-top:2px'>
            INDIAN OCEAN • 1999–2026 • RAG + SQL + VECTOR SEARCH
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# CORE QUERY PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(question: str) -> dict:
    """
    Full RAG pipeline:
    1. Classify intent
    2. Retrieve vector context
    3. Generate SQL
    4. Execute SQL
    5. Render visualizations
    6. Generate scientific response
    """
    result = {
        "question": question,
        "intent":   {},
        "context":  "",
        "sql":      "",
        "df":       pd.DataFrame(),
        "insight":  "",
        "error":    None,
        "charts":   [],
        "duration": 0
    }

    t0 = time.time()

    # 1. Intent
    intent = classify_intent(question)
    result["intent"] = intent

    # 2. RAG retrieval
    context = retrieve_context(question, faiss_index, faiss_docs, top_k=6)
    result["context"] = context

    # 3. SQL generation
    try:
        sql = generate_sql_with_rag(question, context, max_rows)
        # Inject quality filter if toggled
        result["sql"] = sql
    except Exception as e:
        result["error"] = f"SQL generation failed: {e}"
        return result

    # 4. Execute
    try:
        df = db.execute(sql).df()
        result["df"] = df
        st.session_state.last_df = df
    except Exception as e:
        result["error"] = f"SQL execution failed: {e}\n\nSQL was:\n{sql}"
        return result

    if df.empty:
        result["error"] = "Query returned no results. Try broadening your search."
        return result

    result["duration"] = round(time.time() - t0, 2)

    # 5. Scientific insight (async-style via spinner)
    try:
        insight = generate_scientific_response(question, df, context)
        result["insight"] = insight
    except Exception as e:
        result["insight"] = f"(Could not generate insight: {e})"

    return result


# ══════════════════════════════════════════════════════════════════════════════
# RENDER RESULT BLOCK
# ══════════════════════════════════════════════════════════════════════════════

def render_result(res: dict):
    df     = res["df"]
    intent = res["intent"]
    sql    = res["sql"]
    insight= res["insight"]

    # ── Metric strip ──────────────────────────────────────────────────────────
    m_cols = st.columns(5)
    m_cols[0].markdown(f"<div class='tile'><div class='tile-val'>{len(df):,}</div><div class='tile-label'>Rows</div></div>", unsafe_allow_html=True)
    m_cols[1].markdown(f"<div class='tile'><div class='tile-val'>{len(df.columns)}</div><div class='tile-label'>Columns</div></div>", unsafe_allow_html=True)

    if "temperature" in df.columns:
        m_cols[2].markdown(f"<div class='tile'><div class='tile-val'>{df['temperature'].mean():.2f}°C</div><div class='tile-label'>Mean Temp</div></div>", unsafe_allow_html=True)
    elif "avg_temperature" in df.columns:
        m_cols[2].markdown(f"<div class='tile'><div class='tile-val'>{df['avg_temperature'].mean():.2f}°C</div><div class='tile-label'>Mean Temp</div></div>", unsafe_allow_html=True)
    else:
        m_cols[2].markdown("<div class='tile'><div class='tile-val'>—</div><div class='tile-label'>Mean Temp</div></div>", unsafe_allow_html=True)

    if "salinity" in df.columns:
        m_cols[3].markdown(f"<div class='tile'><div class='tile-val'>{df['salinity'].mean():.2f}</div><div class='tile-label'>Mean Sal PSU</div></div>", unsafe_allow_html=True)
    elif "float_id" in df.columns:
        m_cols[3].markdown(f"<div class='tile'><div class='tile-val'>{df['float_id'].nunique()}</div><div class='tile-label'>Floats</div></div>", unsafe_allow_html=True)
    else:
        m_cols[3].markdown("<div class='tile'><div class='tile-val'>—</div><div class='tile-label'>Mean Sal</div></div>", unsafe_allow_html=True)

    m_cols[4].markdown(f"<div class='tile'><div class='tile-val'>{res['duration']}s</div><div class='tile-label'>Query Time</div></div>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_viz, tab_table, tab_insight, tab_sql, tab_export = st.tabs([
        "📊  Visualizations",
        "📋  Data Table",
        "🧬  Scientific Analysis",
        "⚙️  SQL & Context",
        "📥  Export"
    ])

    with tab_viz:
        rendered = render_all(df, intent, st)
        if not rendered:
            st.info("💡 No specific chart matched. The data table is in the next tab.")

    with tab_table:
        st.markdown(f"<div class='sec-head'>{len(df):,} records — {len(df.columns)} columns</div>", unsafe_allow_html=True)
        fmt = {c: "{:.4f}" for c in df.select_dtypes(include=[np.number]).columns}
        st.dataframe(
            df.style.format(fmt, na_rep="—"),
            use_container_width=True,
            height=420
        )

    with tab_insight:
        st.markdown(f"""
        <div class='msg-ai' style='margin:0;font-size:0.92rem;line-height:1.7'>
            {insight}
        </div>
        """, unsafe_allow_html=True)

        # Show retrieved context
        if res["context"]:
            with st.expander("📚 Retrieved RAG Context", expanded=False):
                for line in res["context"].split("\n"):
                    if line.strip():
                        st.markdown(f"<div style='font-family:DM Mono,monospace;font-size:0.72rem;color:#3a6a5a;padding:2px 0'>{line}</div>", unsafe_allow_html=True)

    with tab_sql:
        if show_sql:
            st.markdown("<div class='sec-head'>Generated SQL</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='sql-box'>{sql}</div>", unsafe_allow_html=True)

        st.markdown("<div class='sec-head'>Intent Classification</div>", unsafe_allow_html=True)
        intent_display = {k: v for k, v in intent.items() if v and v is not False}
        st.json(intent_display)

        # Column info
        st.markdown("<div class='sec-head'>Result Columns</div>", unsafe_allow_html=True)
        col_info = pd.DataFrame({
            "Column": df.columns,
            "Type":   df.dtypes.astype(str).values,
            "Non-null": df.count().values,
            "Sample": [str(df[c].iloc[0]) if len(df) > 0 else "—" for c in df.columns]
        })
        st.dataframe(col_info, use_container_width=True, height=200)

    with tab_export:
        st.markdown("<div class='sec-head'>Download Your Data</div>", unsafe_allow_html=True)
        ex_col1, ex_col2, ex_col3 = st.columns(3)

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        with ex_col1:
            st.download_button(
                "⬇️ CSV",
                data=to_csv(df),
                file_name=f"argo_export_{ts}.csv",
                mime="text/csv",
                use_container_width=True
            )
            st.caption("Comma-separated values")

        with ex_col2:
            st.download_button(
                "⬇️ ASCII",
                data=to_ascii(df, title=res["question"]),
                file_name=f"argo_export_{ts}.txt",
                mime="text/plain",
                use_container_width=True
            )
            st.caption("Formatted ASCII table (ODV-style)")

        with ex_col3:
            nc_bytes = to_netcdf(df)
            st.download_button(
                "⬇️ NetCDF",
                data=nc_bytes,
                file_name=f"argo_export_{ts}.nc",
                mime="application/x-netcdf",
                use_container_width=True
            )
            st.caption("NetCDF4 CF-1.8 format")


# ══════════════════════════════════════════════════════════════════════════════
# CHAT HISTORY
# ══════════════════════════════════════════════════════════════════════════════

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div class='msg-user'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        # AI response = just the summary text; full result is rendered inline
        if msg.get("is_summary"):
            st.markdown(f"<div class='msg-ai'>{msg['content']}</div>", unsafe_allow_html=True)

        # Re-render stored results
        if msg.get("result"):
            render_result(msg["result"])


# ══════════════════════════════════════════════════════════════════════════════
# QUICK FIRE FROM SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

incoming = None
if st.session_state.quick_fire:
    incoming = st.session_state.quick_fire
    st.session_state.quick_fire = None


# ══════════════════════════════════════════════════════════════════════════════
# CHAT INPUT BAR
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("<hr>", unsafe_allow_html=True)

inp_col, btn_col = st.columns([7, 1])
with inp_col:
    user_text = st.text_input(
        "chat_input",
        placeholder="Ask anything — e.g. 'Show salinity profiles near the equator in March 2023'",
        label_visibility="collapsed",
        key="main_input",
        value=incoming or ""
    )
with btn_col:
    send = st.button("Send →", use_container_width=True)

# Quick chips
chip_cols = st.columns(4)
quick = [
    "Show all floats 2022 map",
    "Compare temp 2019 vs 2022",
    "Oxygen depth profile",
    "Arabian Sea salinity 2020",
]
for i, (cc, q) in enumerate(zip(chip_cols, quick)):
    if cc.button(q, key=f"chip_{i}"):
        user_text = q
        send = True


# ══════════════════════════════════════════════════════════════════════════════
# PROCESS QUERY
# ══════════════════════════════════════════════════════════════════════════════

if (send or incoming) and user_text.strip():
    question = user_text.strip()

    # Show user bubble
    st.markdown(f"<div class='msg-user'>{question}</div>", unsafe_allow_html=True)
    st.session_state.messages.append({"role": "user", "content": question})

    # Run pipeline
    with st.spinner("🔍 Retrieving context · Generating SQL · Querying ARGO database..."):
        result = run_pipeline(question)

    if result["error"]:
        err_msg = f"❌ {result['error']}"
        st.markdown(f"<div class='msg-ai'>{err_msg}</div>", unsafe_allow_html=True)
        st.session_state.messages.append({
            "role": "assistant",
            "content": err_msg,
            "is_summary": True
        })
    else:
        df = result["df"]
        summary = (
            f"Found **{len(df):,}** records · "
            f"{df['float_id'].nunique()} floats · " if "float_id" in df.columns else ""
            f"Query completed in **{result['duration']}s**"
        )
        st.markdown(f"<div class='msg-ai'>{summary}</div>", unsafe_allow_html=True)

        render_result(result)

        # Log
        st.session_state.query_log.append({
            "time": datetime.utcnow().isoformat(),
            "question": question,
            "rows": len(df),
            "sql": result["sql"]
        })
        st.session_state.messages.append({
            "role": "assistant",
            "content": summary,
            "is_summary": True,
            "result": result
        })

    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# EMPTY STATE
# ══════════════════════════════════════════════════════════════════════════════

if not st.session_state.messages:
    st.markdown("""
    <div style='text-align:center;padding:60px 20px 40px;'>
        <div style='font-size:3.5rem;filter:drop-shadow(0 0 20px rgba(0,220,200,0.4))'>🌊</div>
        <div style='font-family:Outfit,sans-serif;font-size:1.4rem;font-weight:600;
                    color:#1a4a6a;margin-top:14px;letter-spacing:-0.3px'>
            Ask anything about the Indian Ocean
        </div>
        <div style='font-family:DM Mono,monospace;font-size:0.75rem;
                    color:#1a3a5a;margin-top:8px;letter-spacing:1px'>
            RAG · SQL · Vector Search · 1999–2026 ARGO Floats
        </div>
        <div style='margin-top:28px;display:flex;flex-wrap:wrap;justify-content:center;gap:6px'>
    """, unsafe_allow_html=True)

    example_queries = [
        "Show salinity profiles near equator March 2023",
        "Compare BGC params Arabian Sea last 6 months",
        "Float trajectories 2022",
        "Temperature trend 2010–2022",
        "Depth profile oxygen chlorophyll",
        "Surface temp heatmap 2023",
    ]
    for eq in example_queries:
        st.markdown(f"<div class='chip'>▷ {eq}</div>", unsafe_allow_html=True)

    st.markdown("</div></div>", unsafe_allow_html=True)
