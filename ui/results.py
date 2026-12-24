"""Common compact presentation for algorithm metrics."""

import streamlit as st

from core.result import Metric


def format_metric(value: Metric) -> str:
    return f"{value:,.2f}" if isinstance(value, float) else str(value)


def metric_grid(values: dict[str, Metric], *, columns: int = 6) -> None:
    with st.container(key="metrics", gap="xsmall"):
        st.subheader("Metrics")
        items = list(values.items())
        for offset in range(0, len(items), columns):
            row = items[offset : offset + columns]
            for column, (label, value) in zip(st.columns(len(row), gap="xsmall"), row, strict=True):
                column.metric(label, format_metric(value))
