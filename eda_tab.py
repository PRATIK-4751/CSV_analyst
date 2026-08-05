# Auto EDA tab: summary stats and charts for the uploaded CSV.

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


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

    st.markdown("### Quick Insights")
    insights = []

    if len(numeric_columns) >= 2:
        corr = data[numeric_columns].corr()
        best = None
        for i in range(len(corr.columns)):
            for j in range(i):
                r = corr.iloc[i, j]
                if not pd.isna(r) and (best is None or abs(r) > abs(best[2])):
                    best = (corr.columns[i], corr.columns[j], r)
        if best is not None:
            r = best[2]
            strength = "strong" if abs(r) > 0.7 else ("moderate" if abs(r) > 0.4 else "weak")
            direction = "positive" if r > 0 else "negative"
            insights.append(
                f"- **Top finding:** {best[0]} and {best[1]} have a {strength} {direction} "
                f"correlation (r = {r:.2f})."
            )

    for c in numeric_columns:
        q1 = data[c].quantile(0.25)
        q3 = data[c].quantile(0.75)
        iqr = q3 - q1
        if not iqr:
            continue
        n_out = int(((data[c] < q1 - 1.5 * iqr) | (data[c] > q3 + 1.5 * iqr)).sum())
        if n_out:
            insights.append(f"- **Outliers:** {c} has {n_out} possible outlier(s) (1.5×IQR rule).")

    if insights:
        for line in insights:
            st.markdown(line)
    else:
        st.info("No notable insights found.")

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
