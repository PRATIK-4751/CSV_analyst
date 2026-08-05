# SQL Query tab: write a query, see the result, and turn it into a chart.

import time

import pandas as pd
import plotly.express as px
import streamlit as st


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
