"""Common compact presentation for algorithm metrics."""

import streamlit as st

from core.result import Metric


def format_metric(value: Metric, *, digits: int = 2) -> str:
    if not isinstance(value, float):
        return str(value)
    if 0 < abs(value) < 10**-digits:
        return f"{value:.3g}"
    return f"{value:,.{digits}f}"


def metric_grid(values: dict[str, Metric]) -> None:
    if not values:
        return
    with st.container(key="metrics", gap="xsmall"):
        st.subheader("Metrics")
        with st.container(key="values", horizontal=True, gap="small"):
            for label, value in values.items():
                st.metric(label, format_metric(value))
