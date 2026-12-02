"""Dashboard tab: mastery per topic (Plotly), reviews due today, pages indexed."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.common import Ctx, get_deps

BAR = "#257de0"  # single-series blue (reference palette slot 1)
THRESHOLD = 0.6  # ProgressAgent's weak threshold


def mastery_chart(topics) -> go.Figure:
    # Weakest at the top: Plotly draws the first category at the bottom, so reverse.
    rows = list(reversed(topics))
    labels = [f"{t.mastery:.0%}" + ("  ⚠ weak" if t.mastery < THRESHOLD else "") for t in rows]
    fig = go.Figure(go.Bar(
        x=[t.mastery for t in rows], y=[t.topic for t in rows], orientation="h",
        marker={"color": BAR}, width=0.55, text=labels, textposition="outside", cliponaxis=False,
        customdata=[[t.correct, t.attempts] for t in rows],
        hovertemplate="<b>%{y}</b><br>mastery %{x:.0%}<br>%{customdata[0]} of %{customdata[1]} correct<extra></extra>",
    ))
    fig.add_vline(x=THRESHOLD, line={"dash": "dash", "width": 1, "color": "#888888"},
                  annotation_text="weak below 60%", annotation_position="top")
    fig.update_layout(
        barcornerradius=4, height=max(220, 44 * len(rows) + 80), margin={"l": 10, "r": 70, "t": 30, "b": 30},
        xaxis={"range": [0, 1.0], "tickformat": ".0%", "showgrid": True, "gridwidth": 1, "zeroline": False},
        yaxis={"showgrid": False}, showlegend=False,
    )
    return fig


def render(ctx: Ctx) -> None:
    deps = get_deps()
    st.subheader(f"Dashboard · {ctx.user}")
    rep = deps.progress.report(ctx.user)
    due = deps.progress.get_due_reviews(ctx.user, limit=50)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Your pages", deps.index.count(owner=ctx.user), border=True)
    c2.metric("Questions answered", rep.total_attempts, border=True)
    c3.metric("Accuracy", f"{rep.accuracy:.0%}" if rep.total_attempts else "–", border=True)
    c4.metric("Reviews due today", len(due), border=True)

    if not rep.topics:
        st.info("No quiz results yet. Take a quiz or some flashcards and your mastery per topic will show up here.")
        return

    st.markdown("#### Mastery per topic")
    st.caption("Recent answers count most. Topics below 60% are your weak topics; they get extra focus in quizzes "
               "and explanations.")
    st.plotly_chart(mastery_chart(rep.topics), width="stretch", config={"displayModeBar": False})
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame([{"topic": t.topic, "mastery": round(t.mastery, 2), "correct": t.correct,
                                    "attempts": t.attempts, "last practiced": t.last_seen.strftime("%Y-%m-%d")}
                                   for t in rep.topics]), hide_index=True)

    st.markdown("#### Reviews due")
    if not due:
        st.caption("Nothing due right now. 🎉")
    else:
        st.dataframe(pd.DataFrame([{
            "topic": d.topic, "type": d.item.__class__.__name__,
            "question": getattr(d.item, "question", None) or getattr(d.item, "front", ""),
            "due": d.due_at.strftime("%Y-%m-%d %H:%M"),
        } for d in due]), hide_index=True)
        st.caption("Start them from the Quiz or Flashcards tab → Study: Due reviews.")
