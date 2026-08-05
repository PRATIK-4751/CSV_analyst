# AI Chat tab: ask questions about the data and visualize columns.

import pandas as pd
import plotly.express as px
import streamlit as st


def _chat(messages, backend, model, api_key, api_endpoint):
    """Send a list of messages to the selected model and return the text reply."""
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
    resp = client.chat.completions.create(model=model, messages=messages)
    if resp and resp.choices:
        return resp.choices[0].message.content or ""
    return ""


def _history(messages):
    """Plain role/content view of the chat so far (drops stored grounding data)."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def _extract_sql(text):
    """Pull the DuckDB SQL statement out of a model reply."""
    if not text:
        return ""
    lines = text.replace("```", "").splitlines()
    sql_lines = []
    started = False
    for line in lines:
        stripped = line.strip()
        if not started:
            if stripped.upper().startswith("SELECT") or stripped.upper().startswith("WITH"):
                started = True
            else:
                continue
        if not stripped:
            break
        if stripped.endswith(";"):
            sql_lines.append(stripped[:-1])
            break
        sql_lines.append(stripped)
    return " ".join(sql_lines).strip()


def _ask_model(question, data, backend, model, api_key, api_endpoint, history):
    """Fallback: answer from a 5-row preview when SQL is not appropriate."""
    preview = data.head(5).to_csv(index=False)
    messages = [{"role": "system", "content": f"Data preview (first 5 rows):\n{preview}"}]
    messages += history[-20:]
    return _chat(messages, backend, model, api_key, api_endpoint)


def _ask_sql_answer(question, data, backend, model, api_key, api_endpoint, history):
    """Answer over the full table: generate SQL, run it, then word the reply.

    Returns {"answer", "sql", "result"}. When SQL is not suitable or fails,
    answer is None and the caller falls back to the preview path.
    """
    columns = "\n".join(f"- {c} ({data[c].dtype})" for c in data.columns)
    sql_messages = [
        {"role": "system", "content": (
            "You write DuckDB SQL queries. A table named `data` holds the whole dataset.\n"
            f"Columns and their types:\n{columns}\n\n"
            "Reply with ONLY the SQL query and nothing else. "
            "If the question cannot be answered with a query (a greeting, a question "
            "about this app, general chat), reply with just NO_QUERY."
        )},
        {"role": "user", "content": question},
    ]
    sql_reply = _chat(sql_messages, backend, model, api_key, api_endpoint)
    sql = _extract_sql(sql_reply)
    if not sql or "NO_QUERY" in sql_reply.upper():
        return {"answer": None, "sql": None, "result": None}

    try:
        import duckdb
        con = duckdb.connect()
        con.register("data", data)
        result = con.execute(sql).df()
    except Exception:
        return {"answer": None, "sql": sql, "result": None}

    if result.shape[0] > 100:
        result = result.head(100)

    result_csv = result.head(20).to_csv(index=False)
    answer_messages = [
        {"role": "system", "content": (
            "You answer questions about a dataset. "
            "Everything you say must be based on the real SQL results below.\n"
            f"SQL results (first 20 rows, CSV):\n{result_csv}"
        )},
    ] + history[-10:]
    answer = _chat(answer_messages, backend, model, api_key, api_endpoint)
    return {"answer": answer, "sql": sql, "result": result}


def _render_grounding(sql, result):
    """Show the exact SQL and result rows an answer is based on."""
    with st.expander("Data used for this answer"):
        st.markdown("**SQL query**")
        st.code(sql, language="sql")
        if result is not None:
            st.markdown(f"**Result rows** ({len(result)})")
            st.dataframe(result, use_container_width=True, hide_index=True, height=250)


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
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant" and m.get("sql"):
                _render_grounding(m["sql"], m.get("result"))

    with st.expander("Visualize this data"):
        _viz_controls(data, prefix="chat_viz")

    prompt = st.session_state.pop("pending_chat", None)
    inp = st.chat_input("Ask about your data...")
    if inp:
        prompt = inp

    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            backend = st.session_state.get("model_backend", "Ollama (local)")
            model = st.session_state.get("model", "")
            api_key = st.session_state.get("api_key", "")
            api_endpoint = st.session_state.get("api_endpoint", "")
            history = _history(st.session_state.messages)

            # Try SQL on the full table first, fall back to the preview when unsuitable.
            outcome = _ask_sql_answer(prompt, data, backend, model, api_key, api_endpoint, history)
            if outcome["answer"] is None:
                reply = _ask_model(prompt, data, backend, model, api_key, api_endpoint, history)
                outcome = {"answer": reply, "sql": None, "result": None}

            answer = outcome["answer"]
        st.markdown(answer or "_No response._")
        if outcome["sql"] is not None:
            _render_grounding(outcome["sql"], outcome["result"])
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sql": outcome["sql"],
            "result": outcome["result"],
        })
