"""
Streamlit UI components for rendering research analysis.
"""

import streamlit as st
from components.charts import *


def safe_get(d, key, default=None):
    """Safely get nested dict values."""
    if not isinstance(d, dict):
        return default
    return d.get(key, default)


def render_paper_analysis(analysis: dict):
    """Render individual paper analysis."""
    st.markdown(f"### {safe_get(analysis, 'title', 'Paper')}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Novelty Score",
            safe_get(analysis, "novelty_score", "N/A"),
            "/10"
        )
    with col2:
        st.metric(
            "Relevance",
            safe_get(analysis, "relevance", "Medium")
        )

    with st.expander("Main Contribution"):
        st.write(safe_get(analysis, "main_contribution", "Not analyzed"))

    with st.expander("Methodology"):
        st.write(safe_get(analysis, "methodology", "Not analyzed"))

    with st.expander("Key Results"):
        results = safe_get(analysis, "key_results", [])
        if isinstance(results, list):
            for r in results:
                st.write(f"- {r}")
        else:
            st.write(results)

    with st.expander("Limitations"):
        limitations = safe_get(analysis, "limitations", [])
        if isinstance(limitations, list):
            for l in limitations:
                st.write(f"- {l}")
        else:
            st.write(limitations)

    st.divider()


def render_literature_review(review: dict):
    """Render literature review sections."""
    st.markdown("## Literature Review")

    sections = {
        "introduction": "**Introduction**",
        "historical_context": "**Historical Context**",
        "current_sota": "**Current State of Art**",
        "methodologies": "**Methodological Approaches**",
        "challenges": "**Open Challenges**",
        "future_directions": "**Future Directions**",
    }

    for key, title in sections.items():
        content = safe_get(review, key, "")
        if content:
            st.markdown(title)
            st.write(content)
            st.divider()


def render_trends(trends: dict):
    """Render trend analysis."""
    st.markdown("## Research Trends")

    trend_categories = {
        "emerging_techniques": "🚀 Emerging Techniques",
        "popular_architectures": "🏗️ Popular Architectures",
        "key_datasets": "📊 Key Datasets",
        "growing_research_areas": "📈 Growing Research Areas",
        "declining_areas": "📉 Declining Areas",
    }

    for key, label in trend_categories.items():
        items = safe_get(trends, key, [])
        if items:
            st.markdown(f"### {label}")
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        st.markdown(f"- **{item.get('name', item)}**: {item.get('reason', '')}")
                    else:
                        st.markdown(f"- {item}")
            else:
                st.write(items)
            st.divider()


def render_research_gaps(gaps: dict):
    """Render research gap analysis."""
    st.markdown("## Research Gaps & Opportunities")

    gap_types = {
        "common_limitations": "⚠️ Common Limitations",
        "contradictions": "🔄 Contradictions in Literature",
        "unexplored_combinations": "💡 Unexplored Combinations",
        "scalability_issues": "📏 Scalability Issues",
        "dataset_gaps": "📚 Dataset Gaps",
    }

    for key, label in gap_types.items():
        items = safe_get(gaps, key, [])
        if items:
            st.markdown(f"### {label}")
            if isinstance(items, list):
                for item in items:
                    st.write(f"- {item}")
            else:
                st.write(items)
            st.divider()


def render_future_work(recommendations: list):
    """Render future work recommendations."""
    st.markdown("## Recommended Future Research Projects")

    for i, project in enumerate(recommendations[:10], 1):
        with st.expander(
            f"Project {i}: {safe_get(project, 'title', 'Untitled')}"
        ):
            st.markdown("**Problem Statement**")
            st.write(safe_get(project, "problem_statement", ""))

            st.markdown("**Proposed Approach**")
            st.write(safe_get(project, "proposed_approach", ""))

            st.markdown("**Expected Impact**")
            st.write(safe_get(project, "expected_impact", ""))

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Required Resources**")
                st.write(safe_get(project, "required_resources", ""))
            with col2:
                st.markdown("**Timeline**")
                st.write(safe_get(project, "timeline_estimate", ""))
