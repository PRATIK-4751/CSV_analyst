# AI Chat tab: ask questions about the data and visualize columns.

import pandas as pd
import plotly.express as px
import streamlit as st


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
        with st.chat_message(m["role"]):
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
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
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
