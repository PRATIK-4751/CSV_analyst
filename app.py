"""AI CSV Analyst — Streamlit app for auto-EDA, SQL queries, and AI chat over CSV data."""

import json
import logging
import re
import time
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI CSV Analyst", layout="wide", initial_sidebar_state="expanded")

cloud_defaults: dict[str, str] = {"endpoint": "", "api_key": "", "model": ""}
try:
    nv = st.secrets.get("nvidia", {})
    cloud_defaults["endpoint"] = nv.get("endpoint", "")
    cloud_defaults["api_key"] = nv.get("api_key", "")
    cloud_defaults["model"] = nv.get("model", "")
except (AttributeError, KeyError) as exc:
    logger.debug("No NVIDIA secrets found: %s", exc)

# CSS + dark theme toggle

st.markdown("""
<style>
    .block-container { padding-top: 2rem !important; max-width: 1200px; }
    .section-title { font-size: 1.1rem; font-weight: 500; margin: 1.5rem 0 0.75rem 0; }
    .stat-line { font-size: 0.8rem; margin-top: -0.25rem; }
    kbd { font-family: 'SF Mono', 'JetBrains Mono', monospace; font-size: 0.8em; }
    hr { margin: 1.5rem 0; }
    .tag { display: inline-block; font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.05em; padding: 0.1rem 0.4rem; border-radius: 9999px; font-family: 'SF Mono', monospace; font-weight: 500; }
    [data-testid="stChatMessageContent"] p { margin: 0; }
    #theme-wrap { position: fixed; top: 14px; right: 14px; z-index: 9999; display: flex; align-items: center; gap: 6px; }
    #theme-btn { background: none; border: none; cursor: pointer; padding: 6px; border-radius: 8px; display: flex; align-items: center; justify-content: center; opacity: 0.55; transition: opacity 0.2s; }
    #theme-btn:hover { opacity: 1; background: rgba(128,128,128,0.12); }
    #theme-btn svg { width: 18px; height: 18px; }
    [data-theme="dark"] { --bg: #0E1117; --bg2: #1B1E26; --fg: #E8E8E8; --fg2: #B0B0B0; --border: #333; --card: #1A1D24; }
    [data-theme="dark"] .stApp, [data-theme="dark"] [data-testid="stHeader"], [data-theme="dark"] [data-testid="stToolbar"] { background: var(--bg) !important; }
    [data-theme="dark"] [data-testid="stSidebar"] { background: var(--bg2) !important; }
    [data-theme="dark"] [data-testid="stSidebar"] * { color: var(--fg) !important; }
    [data-theme="dark"] .stApp, [data-theme="dark"] .main, [data-theme="dark"] .block-container { background: var(--bg) !important; }
    [data-theme="dark"] .stApp p, [data-theme="dark"] .stApp h1, [data-theme="dark"] .stApp h2, [data-theme="dark"] .stApp h3,
    [data-theme="dark"] .stApp h4, [data-theme="dark"] .stApp h5, [data-theme="dark"] .stApp h6,
    [data-theme="dark"] .stApp label, [data-theme="dark"] .stApp span, [data-theme="dark"] .stApp li,
    [data-theme="dark"] .stApp .stMarkdown, [data-theme="dark"] .stApp .stText,
    [data-theme="dark"] .stApp div, [data-theme="dark"] .stApp [data-testid="stMetricValue"],
    [data-theme="dark"] .stApp [data-testid="stMetricLabel"], [data-theme="dark"] .stApp code,
    [data-theme="dark"] .stApp small, [data-theme="dark"] .stApp .st-c0,
    [data-theme="dark"] .stApp .st-dg, [data-theme="dark"] .stApp [data-testid="stMetricDelta"] { color: var(--fg) !important; }
    [data-theme="dark"] .stApp [data-testid="stMetricDelta"] { color: var(--fg2) !important; }
    [data-theme="dark"] [data-testid="stChatMessage"] { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 12px; padding: 0.75rem; }
    [data-theme="dark"] [data-testid="stChatInput"] textarea { background: var(--bg2) !important; color: var(--fg) !important; border: 1px solid var(--border) !important; }
    [data-theme="dark"] [data-testid="stChatInput"] { background: transparent !important; }
    [data-theme="dark"] [data-testid="StyledFullScreenButton"] svg { color: var(--fg) !important; }
    [data-theme="dark"] .stTabs [data-baseweb="tab"] { color: var(--fg2) !important; }
    [data-theme="dark"] .stTabs [aria-selected="true"] { color: var(--fg) !important; }
    [data-theme="dark"] [data-testid="stTable"], [data-theme="dark"] .stDataFrame { background: var(--card) !important; color: var(--fg) !important; }
    [data-theme="dark"] [data-testid="stStatusWidget"] { background: var(--card) !important; border: 1px solid var(--border) !important; }
    [data-theme="dark"] [data-testid="stExpander"] { background: var(--card) !important; border: 1px solid var(--border) !important; }
    [data-theme="dark"] [data-testid="stExpander"] summary { color: var(--fg) !important; }
    [data-theme="dark"] .st-bb, [data-theme="dark"] .st-bc, [data-theme="dark"] .st-at, [data-theme="dark"] .st-au { background: var(--bg2) !important; }
    [data-theme="dark"] .st-bo, [data-theme="dark"] .st-bn, [data-theme="dark"] .st-bm { background: var(--bg2) !important; }
    [data-theme="dark"] .stApp .st-bq, [data-theme="dark"] .stApp .st-bp, [data-theme="dark"] .stApp .st-br { background: var(--bg2) !important; }
    [data-theme="dark"] .row-widget.stSelect > div[data-baseweb="select"] { background: var(--bg2) !important; }
    [data-theme="dark"] [data-baseweb="select"] * { background: var(--bg2) !important; color: var(--fg) !important; }
    [data-theme="dark"] [data-baseweb="input"] input { background: var(--bg2) !important; color: var(--fg) !important; }
    [data-theme="dark"] .st-bx, [data-theme="dark"] .st-by { background: var(--bg2) !important; }
    [data-theme="dark"] .stTextInput input { background: var(--bg2) !important; color: var(--fg) !important; }
    [data-theme="dark"] .stNumberInput input { background: var(--bg2) !important; color: var(--fg) !important; }
    [data-theme="dark"] .stTextArea textarea { background: var(--bg2) !important; color: var(--fg) !important; }
    [data-theme="dark"] [role="dialog"] { background: var(--bg) !important; }
    [data-theme="dark"] .st-b { background: var(--bg) !important; }
    [data-theme="dark"] [data-testid="stFileUploader"] { background: var(--card) !important; border: 1px dashed var(--border) !important; }
    [data-theme="dark"] [data-testid="baseButton-primary"] { background: #4A90D9 !important; color: #fff !important; }
    [data-theme="dark"] .tag { --tag-bg: #333 !important; --pastel-blue: #1A2A3A !important; --pastel-blue-text: #7BB8E8 !important; }
</style>
<script>
(function(){
    const html = document.documentElement;
    const saved = localStorage.getItem('theme');
    if (saved === 'dark') { html.setAttribute('data-theme', 'dark'); }
    window.__toggleTheme = function() {
        const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
        html.setAttribute('data-theme', next);
        localStorage.setItem('theme', next);
    };
})();
</script>
<div id="theme-wrap"><button id="theme-btn" onclick="__toggleTheme()" title="Toggle theme">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
        <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
    </svg>
</button></div>
""", unsafe_allow_html=True)


# Helpers


def _build_dataset_info(df: pd.DataFrame, df_name: str, num_cols: list[str], cat_cols: list[str]) -> str:
    """Build a context string describing the dataset for the LLM system prompt."""
    info = (
        f"Dataset: {df_name}\n"
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
        f"Numeric columns: {num_cols}\n"
        f"Categorical columns: {cat_cols}\n"
        "Column details:\n"
    )
    for c in df.columns:
        dtype = df[c].dtype
        sample = df[c].dropna().head(3).tolist()
        info += f"  - {c} ({dtype}): sample values {sample}\n"
    return info


def _parse_charts(answer: str, df: pd.DataFrame) -> list[go.Figure]:
    """Extract chart JSON blocks from the AI response and return Plotly figures."""
    charts: list[go.Figure] = []
    color_seq = px.colors.qualitative.Plotly

    for match in re.finditer(r"```json\n(.*?)\n```", answer, re.DOTALL):
        try:
            spec = json.loads(match.group(1))
            c = spec.get("chart", spec)
            chart_type = c.get("type", "")
            x = c.get("x")
            y = c.get("y")
            title = c.get("title", "")

            fig = None
            if chart_type == "bar" and x and y:
                fig = px.bar(df, x=x, y=y, title=title, color_discrete_sequence=color_seq)
            elif chart_type == "line" and x and y:
                fig = px.line(df, x=x, y=y, title=title, color_discrete_sequence=color_seq)
            elif chart_type == "scatter" and x and y:
                fig = px.scatter(df, x=x, y=y, title=title, color_discrete_sequence=color_seq)
            elif chart_type == "pie" and x:
                fig = px.pie(df, names=x, values=y, title=title, color_discrete_sequence=color_seq)
            elif chart_type == "histogram" and x:
                fig = px.histogram(df, x=x, title=title, color_discrete_sequence=color_seq)
            elif chart_type == "box" and x:
                fig = px.box(df, x=x, y=y, title=title, color_discrete_sequence=color_seq)

            if fig is not None:
                fig.update_layout(margin=dict(l=10, r=10, t=30, b=20))
                charts.append(fig)
            else:
                logger.warning("Unrecognized chart type or missing columns: %s", chart_type)
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning("Failed to parse chart JSON: %s", exc)

    return charts


def _create_sql_visualization(result: pd.DataFrame, chart_type: str, vx: str, vy: str) -> go.Figure:
    """Create a Plotly figure from SQL query results."""
    fig = None
    if chart_type == "bar":
        fig = px.bar(result, x=vx, y=vy)
    elif chart_type == "line":
        fig = px.line(result, x=vx, y=vy)
    elif chart_type == "scatter":
        fig = px.scatter(result, x=vx, y=vy)
    elif chart_type == "pie":
        fig = px.pie(result, names=vx, values=vy)
    if fig is not None:
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=20))
    return fig


def _render_eda_tab(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> None:
    """Render the Auto EDA tab content."""
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.metric("Rows", f"{df.shape[0]:,}")
    with k2:
        st.metric("Columns", df.shape[1])
    with k3:
        st.metric("Numeric", len(num_cols))
    with k4:
        st.metric("Categorical", len(cat_cols))
    with k5:
        st.metric("Missing", int(df.isna().sum().sum()))
    with k6:
        st.metric("Duplicates", int(df.duplicated().sum()))

    st.markdown("### Column Summary")
    col_info = pd.DataFrame({
        "Column": df.columns,
        "Type": [str(df[c].dtype) for c in df.columns],
        "Non-Null": [df[c].notna().sum() for c in df.columns],
        "Null %": [f"{df[c].isna().mean() * 100:.1f}%" for c in df.columns],
        "Unique": [df[c].nunique() for c in df.columns],
    })
    st.dataframe(col_info, use_container_width=True, hide_index=True)

    if num_cols:
        st.markdown("### Numeric Summary")
        stats = df[num_cols].describe().T
        stats["skew"] = df[num_cols].skew()
        stats["null"] = df[num_cols].isna().sum()
        st.dataframe(stats.round(2), use_container_width=True)

        high_skew = stats["skew"].dropna()
        if len(high_skew):
            skewed = high_skew[high_skew.abs() > 1]
            if len(skewed):
                with st.container(border=True):
                    st.markdown("**Skewed columns** (|skew| > 1):")
                    for c in skewed.index:
                        st.markdown(f"- {c} &mdash; skew = {skewed[c]:.1f}", unsafe_allow_html=True)

    if cat_cols:
        st.markdown("### Categorical Columns")
        cat_grid = st.columns(2)
        for i, c in enumerate(cat_cols):
            vc = df[c].value_counts().head(8)
            with cat_grid[i % 2]:
                st.markdown(f"**{c}** &mdash; {df[c].nunique()} unique, top: {vc.index[0]} ({vc.iloc[0]})", unsafe_allow_html=True)
                fig = px.bar(x=vc.index.astype(str), y=vc.values, labels={"x": "", "y": ""}, height=220)
                fig.update_layout(margin=dict(l=10, r=10, t=10, b=20), showlegend=False,
                                  xaxis_tickfont_size=10, yaxis_tickfont_size=10)
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Distributions")
    if num_cols:
        for i in range(0, len(num_cols), 2):
            row_cols = num_cols[i:i + 2]
            dist_cols = st.columns(len(row_cols))
            for j, c in enumerate(row_cols):
                with dist_cols[j]:
                    fig = px.histogram(df, x=c, marginal="box", height=280)
                    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=20),
                                      xaxis_title=c, yaxis_title="",
                                      xaxis_tickfont_size=10, yaxis_tickfont_size=10)
                    mean_val = df[c].mean()
                    fig.add_vline(x=mean_val, line_dash="dash", line_color="#E74C3C",
                                  annotation_text=f"mean={mean_val:.1f}", annotation_position="top",
                                  annotation_font_size=10)
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown(
                        f'<div class="stat-line">Min {df[c].min():.2f} &middot; '
                        f'Max {df[c].max():.2f} &middot; Mean {mean_val:.2f} &middot; '
                        f'Std {df[c].std():.2f}</div>',
                        unsafe_allow_html=True,
                    )

    st.markdown("### Missing Values")
    miss = df.isna().sum()
    miss = miss[miss > 0]
    if not miss.empty:
        for c in miss.index:
            st.markdown(f"- **{c}**: {miss[c]:,} missing ({miss[c] / len(df) * 100:.1f}%)")
        fig = px.bar(x=miss.index, y=miss.values, labels={"x": "", "y": "Count"}, height=300)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=20),
                          xaxis_tickfont_size=10, yaxis_tickfont_size=10)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No missing values in any column.")

    if len(num_cols) >= 2:
        st.markdown("### Correlation")
        corr = df[num_cols].corr()
        fig = go.Figure(data=go.Heatmap(
            z=corr.round(2).values,
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="RdBu_r",
            showscale=True,
            hoverongaps=False,
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 11},
        ))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=20),
                          xaxis_tickfont_size=10, yaxis_tickfont_size=10)
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

        high_corr: list[str] = []
        for i in range(len(corr.columns)):
            for j in range(i):
                if abs(corr.iloc[i, j]) > 0.7:
                    high_corr.append(f"- **{corr.columns[i]}** &times; **{corr.columns[j]}** &mdash; r = {corr.iloc[i, j]:.2f}")
        if high_corr:
            with st.container(border=True):
                st.markdown("**Strong correlations** (|r| > 0.7):")
                for line in high_corr:
                    st.markdown(line, unsafe_allow_html=True)


def _render_sql_tab(df: pd.DataFrame, num_cols: list[str], df_name: str) -> None:
    """Render the SQL Query tab content."""
    st.markdown("### Query")
    with st.container(border=True):
        st.markdown(f"Write SQL against **{df_name}**. The table is named `data`.")
    with st.expander("Column names and types"):
        st.dataframe(pd.DataFrame({
            "Column": df.columns,
            "Type": [str(df[c].dtype) for c in df.columns],
        }), use_container_width=True, hide_index=True)

    first_num = num_cols[0] if num_cols else "column1"
    examples = [
        "SELECT * FROM data LIMIT 10",
        f"SELECT COUNT(*), COUNT(DISTINCT {first_num}) FROM data",
        f"SELECT * FROM data ORDER BY {first_num} DESC LIMIT 5",
    ]
    if len(num_cols) > 1:
        examples.append(f"SELECT {num_cols[0]}, AVG({num_cols[1]}) FROM data GROUP BY {num_cols[0]} ORDER BY 2 DESC")
    examples = [e for e in examples if e]

    sql = st.text_area("SQL", height=120, value=st.session_state.sql_text,
                       placeholder="SELECT * FROM data LIMIT 10")
    c1, c2 = st.columns([1, 5])
    with c1:
        run = st.button("Run", type="primary")
    with c2:
        if examples:
            eg = st.pills("Examples", examples, label_visibility="collapsed")
            if eg and eg != st.session_state.get("_prev_pill"):
                st.session_state._prev_pill = eg
                st.session_state.sql_text = eg
                st.session_state.sql_auto_run = True
                st.rerun()

    if (run or st.session_state.pop("sql_auto_run", False)) and sql.strip():
        try:
            import duckdb
            con = duckdb.connect()
            con.register("data", df)
            t0 = time.time()
            result = con.execute(sql.strip()).df()
            elapsed = time.time() - t0
            st.session_state.sql_result = result
            st.session_state.sql_text = sql.strip()
            st.success(f"{len(result)} rows in {elapsed:.3f}s")
        except Exception as ex:
            st.error(f"Query failed: {ex}")

    if st.session_state.sql_result is not None:
        result = st.session_state.sql_result
        num_result = result.select_dtypes(include="number").columns.tolist()
        st.dataframe(result, use_container_width=True, hide_index=True)
        if len(num_result) > 0 and len(result) > 1:
            st.markdown("### Visualize")
            vcol1, vcol2, vcol3 = st.columns(3)
            with vcol1:
                ct = st.selectbox("Type", ["bar", "line", "scatter", "pie"], key="sql_ctype")
            with vcol2:
                vx = st.selectbox("X", result.columns, key="sql_cx")
            with vcol3:
                vy = st.selectbox("Y", num_result, key="sql_cy")
            fig = _create_sql_visualization(result, ct, vx, vy)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)


def _render_chat_tab(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str], df_name: str) -> None:
    """Render the AI Chat tab content."""
    with st.container(border=True):
        st.markdown(f"Ask questions about **{df_name}**. The AI responds with analysis and charts when relevant.")

    st.markdown("**Try asking:**")
    eg_cols = st.columns(3)
    eg_prompts = [
        "Top categories by sales",
        "Product with highest profit",
        "Correlation between discount and profit",
        "Region-wise performance",
        "Monthly sales trend",
        "Key insights from this data",
    ]
    for i, q in enumerate(eg_prompts):
        with eg_cols[i % 3]:
            if st.button(q, key=f"eg_{i}"):
                st.session_state.pending_chat = q

    ctx = st.session_state.messages
    if ctx:
        user_count = len([m for m in ctx if m["role"] == "user"])
        asst_count = len([m for m in ctx if m["role"] == "assistant"])
        st.caption(f"{user_count} questions \u00b7 {asst_count} responses")
    if ctx and st.button("Clear chat", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

    for msg in ctx:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "charts" in msg:
                for fig in msg["charts"]:
                    st.plotly_chart(fig, use_container_width=True)

    prompt = None
    if st.session_state.pending_chat:
        prompt = st.session_state.pending_chat
        st.session_state.pending_chat = None

    inp = st.chat_input("Ask about your data...")
    if inp:
        prompt = inp

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            info = _build_dataset_info(df, df_name, num_cols, cat_cols)
            sys_prompt = (
                "You are a precise data analyst. The dataset info is below.\n\n"
                f"{info}\n"
                "Answer the user's question about this data. "
                "Be concise and specific. Include exact numbers and comparisons. "
                "If a chart helps, embed a JSON block:\n"
                '```json\n{"chart": {"type": "bar|line|scatter|pie|histogram|box", '
                '"x": "col", "y": "col", "title": "..."}}\n```\n'
                "Use exact column names."
            )

            place = st.empty()
            status_msg = st.status("Thinking...", expanded=False)

            try:
                full = ""
                msgs_for_api: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
                for msg in st.session_state.messages:
                    msgs_for_api.append({"role": msg["role"], "content": msg["content"]})

                if st.session_state.api_endpoint:
                    from openai import OpenAI
                    client = OpenAI(api_key=st.session_state.api_key, base_url=st.session_state.api_endpoint)
                    stream = client.chat.completions.create(
                        model=st.session_state.model, messages=msgs_for_api, stream=True,
                    )
                    status_msg.update(state="running", label="Generating...")
                    for chunk in stream:
                        token = chunk.choices[0].delta.content or ""
                        full += token
                        place.markdown(full + "\u258c")
                else:
                    import ollama
                    stream = ollama.chat(
                        model=st.session_state.model, messages=msgs_for_api, stream=True,
                    )
                    status_msg.update(state="running", label="Generating...")
                    for chunk in stream:
                        token = chunk["message"]["content"]
                        full += token
                        place.markdown(full + "\u258c")

                status_msg.update(state="complete", label="Done", expanded=False)
                answer = full

            except Exception as e:
                status_msg.update(state="error", label="Failed")
                answer = f"**Error:** `{e}`"

            charts = _parse_charts(answer, df)
            cleaned = re.sub(r"```json\n.*?\n```", "", answer, flags=re.DOTALL).strip()
            place.markdown(cleaned or "_No text response._")
            for fig in charts:
                st.plotly_chart(fig, use_container_width=True)

            st.session_state.messages.append({"role": "assistant", "content": cleaned, "charts": charts})


# Session state defaults

if "messages" not in st.session_state:
    st.session_state.messages = []
if "df" not in st.session_state:
    st.session_state.df = None
if "df_name" not in st.session_state:
    st.session_state.df_name = ""
if "model" not in st.session_state:
    st.session_state.model = ""
if "sql_result" not in st.session_state:
    st.session_state.sql_result = None
if "sql_text" not in st.session_state:
    st.session_state.sql_text = ""
if "pending_chat" not in st.session_state:
    st.session_state.pending_chat = None


# Sidebar

with st.sidebar:
    st.markdown("#### AI CSV Analyst")
    st.divider()

    st.file_uploader("Upload CSV", type="csv", key="uploader")
    if st.session_state.uploader is not None:
        try:
            df_new = pd.read_csv(st.session_state.uploader)
            st.session_state.df = df_new
            st.session_state.df_name = st.session_state.uploader.name
            st.session_state.messages = []
            st.session_state.sql_result = None
            st.session_state.sql_text = ""
        except Exception as ex:
            st.error(f"Failed to read CSV: {ex}")

    if st.session_state.df is not None:
        df = st.session_state.df
        with st.container(border=True):
            st.markdown(f"**{st.session_state.df_name}**")
            st.caption(f"{df.shape[0]:,} rows &times; {df.shape[1]} cols &middot; {df.memory_usage(deep=True).sum() / 1024:.0f} KB")

    st.divider()
    st.markdown("**Model**")
    model_names: list[str] = []
    try:
        import ollama
        raw = ollama.list()
        model_names = [m.model for m in raw.models]
    except Exception as exc:
        logger.debug("Ollama not available: %s", exc)

    user_model = st.text_input("Model name", value="", key="model_input")
    st.session_state.model = (
        user_model.strip()
        or cloud_defaults["model"]
        or (model_names[0] if model_names else "gemma4:31b-cloud")
    )

    st.markdown("**Direct API**")
    user_ep = st.text_input("Endpoint", value="", key="chat_endpoint")
    st.session_state.api_endpoint = user_ep.strip() or cloud_defaults["endpoint"] or ""
    user_ak = st.text_input("API Key", type="password", value="", key="chat_apikey")
    st.session_state.api_key = user_ak.strip() or cloud_defaults["api_key"] or ""

    if st.session_state.df is not None:
        st.divider()
        st.markdown("**Columns**")
        for c in st.session_state.df.columns:
            dtype = st.session_state.df[c].dtype
            miss = st.session_state.df[c].isna().sum()
            is_num = pd.api.types.is_numeric_dtype(dtype)
            tag = "num" if is_num else "cat"
            m = (
                f'<span class="tag" style="background:var(--pastel-blue, #E1F3FE);'
                f'color:var(--pastel-blue-text, #1F6C9F)">{miss}</span>'
                if miss else ""
            )
            st.markdown(
                f'<div style="font-size:0.8rem;padding:0.15rem 0;display:flex;align-items:center;gap:0.3rem;">'
                f'<span class="tag" style="background:var(--tag-bg, #E8E8E8)">{tag}</span>'
                f'<code style="font-size:0.8rem;">{c}</code>{m}</div>',
                unsafe_allow_html=True,
            )


# Main content

if st.session_state.df is None:
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:70vh;text-align:center;">
        <div style="width:48px;height:48px;border:2px solid;border-radius:12px;display:flex;align-items:center;justify-content:center;margin-bottom:1.5rem;opacity:0.4;">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                <polyline points="14 2 14 8 20 8"/>
                <line x1="16" y1="13" x2="8" y2="13"/>
                <line x1="16" y1="17" x2="8" y2="17"/>
            </svg>
        </div>
        <h3 style="margin:0;font-weight:500;">Upload a CSV to get started</h3>
        <p style="margin-top:0.5rem;max-width:360px;opacity:0.7;">Auto EDA and AI chat over your data. Works with Ollama or any OpenAI-compatible API.</p>
    </div>
""", unsafe_allow_html=True)
    st.stop()

df = st.session_state.df
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(exclude="number").columns.tolist()

tab1, tab2, tab3 = st.tabs(["Auto EDA", "SQL Query", "AI Chat"])

with tab1:
    _render_eda_tab(df, num_cols, cat_cols)

with tab2:
    _render_sql_tab(df, num_cols, st.session_state.df_name)

with tab3:
    _render_chat_tab(df, num_cols, cat_cols, st.session_state.df_name)
