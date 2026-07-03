"""
Visualization components using Plotly for research analysis dashboard.

Creates publication-quality charts for trends, comparisons, and metrics.
"""

import plotly.graph_objects as go
import plotly.express as px
from typing import List, Dict


COLORS = {
    "primary": "#6C5CE7",
    "secondary": "#A29BFE",
    "success": "#00B894",
    "warning": "#FDCB6E",
    "danger": "#E17055",
}


def create_trend_chart(
    techniques: List[str], 
    growth_scores: List[float],
    title: str = "Emerging Techniques Trend"
) -> go.Figure:
    """Create a bar chart showing emerging techniques."""
    fig = go.Figure(
        go.Bar(
            x=techniques,
            y=growth_scores,
            marker_color=COLORS["primary"],
            text=growth_scores,
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Technique",
        yaxis_title="Growth Score",
        height=400,
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(15,14,23,1)",
    )
    return fig


def create_dataset_usage_chart(
    datasets: Dict[str, int],
    title: str = "Most Used Datasets"
) -> go.Figure:
    """Create a horizontal bar chart of dataset usage."""
    sorted_data = sorted(datasets.items(), key=lambda x: x[1], reverse=True)[:10]
    names, counts = zip(*sorted_data) if sorted_data else ([], [])

    fig = go.Figure(
        go.Bar(
            y=names,
            x=counts,
            orientation="h",
            marker_color=COLORS["success"],
            text=counts,
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Usage Count",
        height=400,
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(15,14,23,1)",
    )
    return fig


def create_accuracy_comparison_chart(
    papers: Dict[str, float],
    title: str = "Accuracy Comparison"
) -> go.Figure:
    """Create a comparison chart of model accuracies."""
    sorted_papers = sorted(papers.items(), key=lambda x: x[1], reverse=True)[:15]
    names, accs = zip(*sorted_papers) if sorted_papers else ([], [])

    fig = go.Figure(
        go.Bar(
            x=names,
            y=accs,
            marker_color=[COLORS["primary"] if a >= 0.9 else COLORS["warning"] for a in accs],
            text=[f"{a:.1%}" for a in accs],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title="Accuracy",
        height=400,
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(15,14,23,1)",
        xaxis_tickangle=-45,
    )
    return fig


def create_publication_timeline(
    years: List[int],
    counts: List[int],
    title: str = "Publications Over Time"
) -> go.Figure:
    """Create a line chart showing publication timeline."""
    fig = go.Figure(
        go.Scatter(
            x=years,
            y=counts,
            mode="lines+markers",
            line=dict(color=COLORS["primary"], width=3),
            marker=dict(size=8, color=COLORS["secondary"]),
            fill="tozeroy",
            fillcolor="rgba(108,92,231,0.3)",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title="Number of Papers",
        height=400,
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(15,14,23,1)",
    )
    return fig


def create_methodology_pie(
    methods: Dict[str, int],
    title: str = "Methodology Distribution"
) -> go.Figure:
    """Create a pie chart of methodology distribution."""
    fig = go.Figure(
        go.Pie(
            labels=list(methods.keys()),
            values=list(methods.values()),
            marker=dict(
                colors=[
                    COLORS["primary"],
                    COLORS["secondary"],
                    COLORS["success"],
                    COLORS["warning"],
                    COLORS["danger"],
                ]
            ),
        )
    )
    fig.update_layout(
        title=title,
        height=400,
        template="plotly_dark",
        paper_bgcolor="rgba(15,14,23,1)",
    )
    return fig


def create_heatmap(
    data: List[List[float]],
    x_labels: List[str],
    y_labels: List[str],
    title: str = "Correlation Heatmap",
) -> go.Figure:
    """Create a heatmap for correlation analysis."""
    fig = go.Figure(
        go.Heatmap(
            z=data,
            x=x_labels,
            y=y_labels,
            colorscale="Viridis",
            colorbar=dict(title="Score"),
        )
    )
    fig.update_layout(
        title=title,
        height=500,
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(15,14,23,1)",
    )
    return fig
