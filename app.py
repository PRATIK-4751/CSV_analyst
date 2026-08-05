import logging
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI CSV Analyst", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
 .block-container { padding-top: 1rem !important; max-width: 1000px; }
</style>
""", unsafe_allow_html=True)

st.title("AI CSV Analyst")
st.caption("Upload a CSV and explore it with simple EDA, SQL, and AI chat.")


def _sql_chart(result, chart_type, vx, vy):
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


def render_eda_tab(data, numeric_columns, categorical_columns):
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.metric("Rows", f"{data.shape[0]:,}")
    with k2:
        st.metric("Columns", data.shape[1])
    with k3:
        st.metric("Numeric", len(numeric_columns))
    with k4:
        st.metric("Categorical", len(categorical_columns))
    with k5:
        st.metric("Missing", int(data.isna().sum().sum()))
    with k6:
        st.metric("Duplicates", int(data.duplicated().sum()))

    st.markdown("### Column Summary")
    col_info = pd.DataFrame({
        "Column": data.columns,
        "Type": [str(data[c].dtype) for c in data.columns],
        "Non-Null": [data[c].notna().sum() for c in data.columns],
        "Null %": [f"{data[c].isna().mean() * 100:.1f}%" for c in data.columns],
        "Unique": [data[c].nunique() for c in data.columns],
    })
    st.dataframe(col_info, use_container_width=True, hide_index=True)

    if numeric_columns:
        st.markdown("### Numeric Summary")
        stats = data[numeric_columns].describe().T
        stats["skew"] = data[numeric_columns].skew()
        stats["null"] = data[numeric_columns].isna().sum()
        st.dataframe(stats.round(2), use_container_width=True)

        high_skew = stats["skew"].dropna()
        if len(high_skew):
            skewed = high_skew[high_skew.abs() > 1]
            if len(skewed):
                with st.container():
                    st.markdown("**Skewed columns** (|skew| > 1):")
                    for c in skewed.index:
                        st.markdown(f"- {c} — skew = {skewed[c]:.1f}")

    if categorical_columns:
        st.markdown("### Categorical Columns")
        cat_grid = st.columns(2)
        for i, c in enumerate(categorical_columns):
            vc = data[c].value_counts().head(8)
            if vc.empty:
                continue
            with cat_grid[i % 2]:
                st.markdown(f"**{c}** — {data[c].nunique()} unique, top: {vc.index[0]} ({vc.iloc[0]})")
                fig = px.bar(x=vc.index.astype(str), y=vc.values, labels={"x": "", "y": ""}, height=220)
                fig.update_layout(margin=dict(l=10, r=10, t=10, b=20), showlegend=False,
                                  xaxis_tickfont_size=10, yaxis_tickfont_size=10)
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Distributions")
    if numeric_columns:
        for i in range(0, len(numeric_columns), 2):
            row_cols = numeric_columns[i:i + 2]
            dist_cols = st.columns(len(row_cols))
            for j, c in enumerate(row_cols):
                with dist_cols[j]:
                    fig = px.histogram(data, x=c, marginal="box", height=280)
                    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=20),
                                      xaxis_title=c, yaxis_title="")
                    mean_val = data[c].mean()
                    fig.add_vline(x=mean_val, line_dash="dash", line_color="#E74C3C",
                                  annotation_text=f"mean={mean_val:.1f}", annotation_position="top")
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown(
                        f'Min {data[c].min():.2f} · Max {data[c].max():.2f} · Mean {mean_val:.2f} · Std {data[c].std():.2f}'
                    )

    st.markdown("### Missing Values")
    miss = data.isna().sum()
    miss = miss[miss > 0]
    if not miss.empty:
        for c in miss.index:
            st.markdown(f"- **{c}**: {miss[c]:,} missing ({miss[c] / len(data) * 100:.1f}%)")
        fig = px.bar(x=miss.index, y=miss.values, labels={"x": "", "y": "Count"}, height=300)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=20),
                          xaxis_tickfont_size=10, yaxis_tickfont_size=10)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No missing values in any column.")

    if len(numeric_columns) >= 2:
        st.markdown("### Correlation")
        corr = data[numeric_columns].corr()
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

        high_corr = []
        for i in range(len(corr.columns)):
            for j in range(i):
                if abs(corr.iloc[i, j]) > 0.7:
                    high_corr.append(f"- {corr.columns[i]} × {corr.columns[j]} — r = {corr.iloc[i, j]:.2f}")
        if high_corr:
            with st.container():
                st.markdown("**Strong correlations** (|r| > 0.7):")
                for line in high_corr:
                    st.markdown(line)


def render_sql_tab(data, numeric_columns, data_name):
    st.markdown("### Query")
    st.markdown(f"Write SQL against **{data_name}**. The table is named `data`.")
    with st.expander("Column names and types"):
        st.dataframe(pd.DataFrame({
            "Column": data.columns,
            "Type": [str(data[c].dtype) for c in data.columns],
        }), use_container_width=True, hide_index=True)

    first_num = numeric_columns[0] if numeric_columns else "column1"
    examples = [
        "SELECT * FROM data LIMIT 10",
        f"SELECT COUNT(*), COUNT(DISTINCT {first_num}) FROM data",
        f"SELECT * FROM data ORDER BY {first_num} DESC LIMIT 5",
    ]
    if len(numeric_columns) > 1:
        examples.append(
            f"SELECT {numeric_columns[0]}, AVG({numeric_columns[1]}) FROM data "
            f"GROUP BY {numeric_columns[0]} ORDER BY 2 DESC"
        )

    if "sql_textarea" not in st.session_state:
        st.session_state.sql_textarea = st.session_state.get("sql_text", "")

    def _set_example(ex_val):
        st.session_state.sql_textarea = ex_val
        st.session_state.sql_text = ex_val

    ex_cols = st.columns(len(examples))
    for i, ex in enumerate(examples):
        with ex_cols[i]:
            st.button(ex, key=f"ex_sql_{i}", on_click=_set_example, kwargs={"ex_val": ex})

    st.text_area("SQL", height=120, key="sql_textarea",
                 placeholder="SELECT * FROM data LIMIT 10")

    if st.button("Run"):
        sql_to_run = st.session_state.sql_textarea.strip()
        if not sql_to_run:
            st.error("No SQL to run. Choose an example or type a query.")
        else:
            try:
                import duckdb
                con = duckdb.connect()
                con.register("data", data)
                t0 = time.time()
                result = con.execute(sql_to_run).df()
                elapsed = time.time() - t0
                st.session_state.sql_result = result
                st.session_state.sql_text = sql_to_run
                st.success(f"{len(result)} rows in {elapsed:.3f}s")
            except Exception as ex:
                st.error(f"Query failed: {ex}")

    result = st.session_state.get("sql_result")
    if result is not None:
        num_result = result.select_dtypes(include="number").columns.tolist()
        st.dataframe(result, use_container_width=True, hide_index=True, height=400)
        if len(num_result) > 0 and len(result) > 1:
            st.markdown("### Visualize")
            vcol1, vcol2, vcol3 = st.columns(3)
            with vcol1:
                ct = st.selectbox("Type", ["bar", "line", "scatter", "pie"], key="sql_ctype")
            with vcol2:
                vx = st.selectbox("X", result.columns, key="sql_cx")
            with vcol3:
                vy = st.selectbox("Y", num_result, key="sql_cy")
            fig = _sql_chart(result, ct, vx, vy)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)


def _ask_model(history, data, backend, model, api_key, api_endpoint):
    preview = data.head(5).to_csv(index=False)
    messages = [{"role": "system", "content": f"Data preview (first 5 rows):\n{preview}"}]
    messages += list(history)[-20:]

    if backend.startswith("Ollama"):
        if not model:
            return "No model selected. Pick one in the sidebar."
        import ollama
        try:
            resp = ollama.chat(model=model, messages=messages)
        except Exception as ex:
            return f"Model {model} is not available: {ex}"
        if isinstance(resp, dict):
            return resp.get("message", {}).get("content") or str(resp)
        msg = getattr(resp, "message", None)
        if msg is not None:
            return getattr(msg, "content", "") or str(resp)
        return str(resp)

    if not api_key or not api_endpoint or not model:
        return "Missing endpoint, API key, or model name for the custom backend."
    try:
        from openai import OpenAI
    except ImportError:
        return "openai package not installed. Run `pip install openai`."
    client = OpenAI(api_key=api_key, base_url=api_endpoint)
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
    )
    if resp and resp.choices:
        return resp.choices[0].message.content or ""
    return ""


def _viz_controls(data, prefix):
    numeric_choices = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    chart_type = st.selectbox("Type", ["bar", "line", "scatter", "histogram", "pie"], key=f"{prefix}_type")
    xcol = st.selectbox("X", list(data.columns), key=f"{prefix}_x")
    ycol = st.selectbox("Y (numeric)", numeric_choices or list(data.columns), key=f"{prefix}_y")
    if st.button("Show chart", key=f"{prefix}_show"):
        st.session_state[f"{prefix}_shown"] = True
    if not st.session_state.get(f"{prefix}_shown"):
        return
    fig = None
    try:
        if chart_type == "bar":
            fig = px.bar(data, x=xcol, y=ycol)
        elif chart_type == "line":
            fig = px.line(data, x=xcol, y=ycol)
        elif chart_type == "scatter":
            fig = px.scatter(data, x=xcol, y=ycol)
        elif chart_type == "histogram":
            fig = px.histogram(data, x=xcol)
        elif chart_type == "pie":
            fig = px.pie(data, names=xcol, values=ycol)
    except Exception as ex:
        st.error(f"Could not create chart: {ex}")
    if fig is not None:
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)


def render_chat_tab(data, numeric_cols, cat_cols, data_name):
    st.markdown(f"Ask questions about **{data_name}**. The assistant will reply with plain text.")

    st.markdown("**Try asking:**")
    cols = st.columns(3)
    examples = [
        "Top categories by sales",
        "Product with highest profit",
        "Correlation between discount and profit",
        "Region-wise performance",
        "Monthly sales trend",
        "Key insights from this data",
    ]
    for i, ex in enumerate(examples):
        with cols[i % 3]:
            if st.button(ex, key=f"eg_{i}"):
                st.session_state.pending_chat = ex

    if st.session_state.messages:
        user_count = sum(1 for m in st.session_state.messages if m["role"] == "user")
        asst_count = sum(1 for m in st.session_state.messages if m["role"] == "assistant")
        st.caption(f"{user_count} questions · {asst_count} responses")

    if st.button("Clear chat", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

    for m in st.session_state.messages:
        avatar = "🙂" if m["role"] == "user" else "🤖"
        with st.chat_message(m["role"], avatar=avatar):
            st.markdown(m["content"])

    with st.expander("Visualize this data"):
        _viz_controls(data, prefix="chat_viz")

    prompt = st.session_state.pop("pending_chat", None)
    inp = st.chat_input("Ask about your data...")
    if inp:
        prompt = inp

    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            reply = _ask_model(
                st.session_state.messages,
                data,
                st.session_state.get("model_backend", "Ollama (local)"),
                st.session_state.get("model", ""),
                st.session_state.get("api_key", ""),
                st.session_state.get("api_endpoint", ""),
            )
        st.markdown(reply or "_No response._")
        st.session_state.messages.append({"role": "assistant", "content": reply})


defaults = {
    "messages": [],
    "df": None,
    "df_name": "",
    "model": "",
    "sql_result": None,
    "sql_text": "",
    "pending_chat": None,
    "api_key": "",
    "api_endpoint": "",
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

    backend = st.selectbox(
        "Backend",
        ["Ollama (local)", "OpenAI-compatible (custom)"],
        index=0,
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
