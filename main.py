# Main app: page setup, sidebar, and the three tabs.
# Run with: streamlit run main.py  (the cloud entry point is app.py)

import logging
import os

import pandas as pd
import streamlit as st

from chat_tab import render_chat_tab
from eda_tab import render_eda_tab
from sql_tab import render_sql_tab

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _env(name):
    """Read a config value from an environment variable or Streamlit secrets."""
    value = os.environ.get(name, "")
    if value:
        return value
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""

st.set_page_config(page_title="AI CSV Analyst", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
 .block-container { padding-top: 1rem !important; max-width: 1000px; }
</style>
""", unsafe_allow_html=True)

st.title("AI CSV Analyst")
st.caption("Upload a CSV and explore it with simple EDA, SQL, and AI chat.")

defaults = {
    "messages": [],
    "df": None,
    "df_name": "",
    "model": _env("OPENAI_MODEL"),
    "sql_result": None,
    "sql_text": "",
    "pending_chat": None,
    "api_key": _env("OPENAI_API_KEY"),
    "api_endpoint": _env("OPENAI_BASE_URL"),
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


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
            st.session_state.pop("chat_viz_shown", None)
        except Exception as ex:
            st.error(f"Failed to read CSV: {ex}")

    if st.session_state.df is not None:
        df = st.session_state.df
        with st.container():
            st.markdown(f"**{st.session_state.df_name}**")
            size_kb = df.memory_usage(deep=True).sum() / 1024
            st.caption(f"{df.shape[0]:,} rows &times; {df.shape[1]} cols &middot; {size_kb:.0f} KB")

    st.divider()
    st.markdown("**Model / Backend**")

    model_names = []
    try:
        import ollama
        raw = ollama.list()
        model_names = [m.model for m in raw.models]
    except Exception:
        pass

    has_cloud_key = bool(_env("OPENAI_API_KEY"))
    backend = st.selectbox(
        "Backend",
        ["Ollama (local)", "OpenAI-compatible (custom)"],
        index=1 if has_cloud_key else 0,
        key="model_backend",
    )

    if backend.startswith("Ollama"):
        if model_names:
            current = st.session_state.model
            default_idx = model_names.index(current) if current in model_names else 0
            sel = st.selectbox(
                "Model",
                model_names + ["Custom..."],
                index=default_idx,
                key="model_select",
            )
            if sel == "Custom...":
                st.session_state.model = st.text_input(
                    "Model name (custom)",
                    value=current if current not in model_names else "",
                    key="model_input",
                ).strip()
            else:
                st.session_state.model = sel
            if st.session_state.model and st.session_state.model not in model_names and sel != "Custom...":
                st.warning(f"Model '{st.session_state.model}' is not available. Using the first available model instead.")
                st.session_state.model = model_names[0]
        else:
            st.session_state.model = st.text_input(
                "Model name",
                value=st.session_state.model,
                key="model_input",
            ).strip()
        st.session_state.api_endpoint = ""
        st.session_state.api_key = ""
    else:
        st.session_state.api_endpoint = st.text_input(
            "Endpoint (base URL)",
            value=st.session_state.api_endpoint,
            key="chat_endpoint",
        ).strip()
        st.session_state.api_key = st.text_input(
            "API Key",
            type="password",
            value=st.session_state.api_key,
            key="chat_apikey",
        ).strip()
        st.session_state.model = st.text_input(
            "Model name",
            value=st.session_state.model,
            key="model_input_custom",
        ).strip()

    if st.session_state.df is not None:
        st.divider()
        st.markdown("**Columns**")
        for c in st.session_state.df.columns:
            dtype = st.session_state.df[c].dtype
            miss = st.session_state.df[c].isna().sum()
            tag = "num" if pd.api.types.is_numeric_dtype(dtype) else "cat"
            st.write(f"- {tag}  {c} — missing: {miss}")


if st.session_state.df is None:
    st.markdown("""
    ### Upload a CSV to get started

    Auto EDA and a simple AI chat over your data. Upload a file using the sidebar.
    """)
    st.stop()

df = st.session_state.df
numeric_columns = df.select_dtypes(include="number").columns.tolist()
categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

tab1, tab2, tab3 = st.tabs(["Auto EDA", "SQL Query", "AI Chat"])

with tab1:
    render_eda_tab(df, numeric_columns, categorical_columns)
with tab2:
    render_sql_tab(df, numeric_columns, st.session_state.df_name)
with tab3:
    render_chat_tab(df, numeric_columns, categorical_columns, st.session_state.df_name)
