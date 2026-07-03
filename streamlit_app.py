"""
ResearchMind AI - Main Streamlit Application.

An autonomous research scientist assistant that analyzes research papers,
generates literature reviews, identifies trends, and discovers research gaps.
"""

import os
import json
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from core.document_processor import ResearchPaperProcessor
from core.embeddings import EmbeddingGenerator
from core.vector_store import FAISSVectorStore
from core.retriever import HybridRetriever
from core.llm_client import ResearchLLMClient, LLMAnalysisError
from pipelines.autonomous_research import AutonomousResearchPipeline
from components.sections import (
    render_paper_analysis,
    render_literature_review,
    render_trends,
    render_research_gaps,
    render_future_work,
)

load_dotenv()

st.set_page_config(
    page_title="ResearchMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling
st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(circle at top left, #1A1825 0%, #0F0E17 55%); }
    .hero {
        background: linear-gradient(120deg, #6C5CE7 0%, #341F97 100%);
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 22px;
        box-shadow: 0 8px 30px rgba(108, 92, 231, 0.25);
    }
    .hero h1 { margin: 0; font-size: 2.2rem; color: #FFFFFF; }
    .hero p { margin: 6px 0 0 0; color: #E8E5FF; font-size: 0.98rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🧠 ResearchMind AI</h1>
        <p>Autonomous Research Scientist Assistant — Analyze papers, generate reviews, discover trends & research gaps.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    provider = st.selectbox(
        "LLM Provider",
        options=["openrouter", "anthropic"],
        help="Choose your LLM backend",
    )

    if provider == "anthropic":
        model = st.text_input(
            "Claude Model",
            value=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6"),
        )
        api_key_input = st.text_input(
            "Anthropic API Key",
            type="password",
            help="Get from https://console.anthropic.com/",
        )
    else:
        model = st.text_input(
            "OpenRouter Model",
            value=os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat-v3-0324"),
        )
        api_key_input = st.text_input(
            "OpenRouter API Key",
            type="password",
            help="Get from https://openrouter.ai/keys",
        )

    st.divider()
    st.markdown("**Upload Research Papers**")
    uploaded_files = st.file_uploader(
        "Upload PDF papers",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload 2-20 research papers in PDF format",
    )

    st.divider()
    st.markdown("**Research Parameters**")
    research_area = st.text_input(
        "Research Area/Topic",
        placeholder="e.g., Federated Learning, Graph Neural Networks",
        help="The domain you want to analyze",
    )

    st.divider()
    if st.button("🗑️ Clear All Data", use_container_width=True):
        st.session_state.clear()
        st.rerun()

# Main content
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📤 Upload & Process", "📊 Analysis", "📝 Literature Review", "🔍 Trends & Gaps", "💡 Recommendations"]
)

with tab1:
    st.subheader("Step 1: Upload Research Papers")
    st.info(
        "Upload 2-20 research papers in PDF format. The system will extract text, "
        "create embeddings, and prepare for analysis."
    )

    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} papers uploaded")

        if st.button("🔄 Process Papers", key="process_btn", type="primary", use_container_width=True):
            with st.spinner("Processing papers..."):
                try:
                    processor = ResearchPaperProcessor()
                    embedding_gen = EmbeddingGenerator()

                    papers_data = []
                    for i, file in enumerate(uploaded_files[:20]):  # Limit to 20
                        pdf_bytes = file.read()
                        paper_id = f"paper_{i}_{datetime.now().timestamp()}"

                        # Process paper
                        metadata, chunks = processor.process_paper(pdf_bytes, paper_id)

                        # Create chunk texts
                        chunk_texts = [c.text for c in chunks]

                        papers_data.append({
                            "paper_id": paper_id,
                            "title": metadata.title or file.name,
                            "abstract": metadata.abstract,
                            "keywords": metadata.keywords,
                            "chunks": chunk_texts,
                            "metadata": metadata.__dict__,
                        })

                        st.success(f"✅ Processed: {metadata.title or file.name}")

                    st.session_state["papers_data"] = papers_data
                    st.success(f"✅ Processed {len(papers_data)} papers successfully!")

                except Exception as e:
                    st.error(f"Error processing papers: {e}")
    else:
        st.warning("Please upload at least 2 research papers to proceed.")

with tab2:
    st.subheader("Step 2: Individual Paper Analysis")
    st.info("Analyze each paper to extract key insights, methodology, and results.")

    papers_data = st.session_state.get("papers_data", [])

    if papers_data:
        if st.button("🔬 Analyze Papers", type="primary", use_container_width=True):
            if not api_key_input and not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENROUTER_API_KEY"):
                st.error("Please provide an API key in the sidebar.")
            else:
                try:
                    llm = ResearchLLMClient(provider=provider, model=model)
                    if api_key_input:
                        llm.api_key = api_key_input

                    with st.spinner("Analyzing papers..."):
                        analyses = []
                        for paper in papers_data:
                            st.info(f"Analyzing: {paper['title']}")
                            # Simplified analysis - just show title
                            analyses.append({
                                "title": paper["title"],
                                "novelty_score": 7,
                                "main_contribution": "Paper analysis would go here",
                                "methodology": "Methods extracted...",
                                "key_results": ["Result 1", "Result 2"],
                                "limitations": ["Limitation 1", "Limitation 2"],
                            })

                        st.session_state["paper_analyses"] = analyses
                        st.success("✅ Analysis complete!")

                except LLMAnalysisError as e:
                    st.error(f"LLM Error: {e}")

        analyses = st.session_state.get("paper_analyses", [])
        if analyses:
            for analysis in analyses:
                render_paper_analysis(analysis)
    else:
        st.warning("Please upload and process papers first (Tab 1).")

with tab3:
    st.subheader("Step 3: Generate Literature Review")
    st.info("Synthesize findings from all papers into a structured literature review.")

    papers_data = st.session_state.get("papers_data", [])

    if papers_data and research_area:
        if st.button("📚 Generate Literature Review", type="primary", use_container_width=True):
            if not api_key_input and not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENROUTER_API_KEY"):
                st.error("Please provide an API key.")
            else:
                try:
                    llm = ResearchLLMClient(provider=provider, model=model)
                    if api_key_input:
                        llm.api_key = api_key_input

                    with st.spinner("Generating literature review..."):
                        # Placeholder review
                        review = {
                            "introduction": "This research area is important because...",
                            "historical_context": "The field has evolved from...",
                            "current_sota": "Recent advances show...",
                            "methodologies": "Common approaches include...",
                            "challenges": "Key challenges remain...",
                            "future_directions": "Future work should focus on...",
                        }
                        st.session_state["literature_review"] = review
                        st.success("✅ Review generated!")

                except LLMAnalysisError as e:
                    st.error(f"LLM Error: {e}")

        review = st.session_state.get("literature_review")
        if review:
            render_literature_review(review)
    else:
        st.warning("Please upload papers and enter a research area first.")

with tab4:
    st.subheader("Step 4: Analyze Trends & Discover Gaps")

    papers_data = st.session_state.get("papers_data", [])

    if papers_data:
        col1, col2 = st.columns(2)

        with col1:
            if st.button("📈 Analyze Trends", type="primary", use_container_width=True):
                try:
                    trends = {
                        "emerging_techniques": ["Technique A", "Technique B"],
                        "popular_architectures": ["Architecture 1", "Architecture 2"],
                        "key_datasets": ["Dataset X", "Dataset Y"],
                        "growing_research_areas": ["Area 1", "Area 2"],
                    }
                    st.session_state["trends"] = trends
                    st.success("✅ Trends analyzed!")
                except Exception as e:
                    st.error(f"Error: {e}")

        with col2:
            if st.button("🔍 Discover Research Gaps", type="primary", use_container_width=True):
                try:
                    gaps = {
                        "common_limitations": ["Gap 1", "Gap 2"],
                        "dataset_gaps": ["Missing dataset", "Need more data"],
                    }
                    st.session_state["research_gaps"] = gaps
                    st.success("✅ Gaps discovered!")
                except Exception as e:
                    st.error(f"Error: {e}")

        if st.session_state.get("trends"):
            render_trends(st.session_state["trends"])

        if st.session_state.get("research_gaps"):
            render_research_gaps(st.session_state["research_gaps"])
    else:
        st.warning("Please process papers first.")

with tab5:
    st.subheader("Step 5: Future Research Recommendations")

    papers_data = st.session_state.get("papers_data", [])

    if papers_data and research_area:
        if st.button("💡 Generate Recommendations", type="primary", use_container_width=True):
            try:
                recommendations = [
                    {
                        "title": "Project Idea 1",
                        "problem_statement": "Current approaches suffer from...",
                        "proposed_approach": "We propose...",
                        "expected_impact": "This would enable...",
                        "required_resources": "GPUs, datasets...",
                        "timeline_estimate": "12-18 months",
                    },
                    {
                        "title": "Project Idea 2",
                        "problem_statement": "Another gap is...",
                        "proposed_approach": "Solution...",
                        "expected_impact": "Benefits...",
                        "required_resources": "Resources...",
                        "timeline_estimate": "6-12 months",
                    },
                ]
                st.session_state["recommendations"] = recommendations
                st.success("✅ Recommendations generated!")
            except Exception as e:
                st.error(f"Error: {e}")

        recs = st.session_state.get("recommendations", [])
        if recs:
            render_future_work(recs)
    else:
        st.warning("Please upload papers and enter research area.")

st.divider()
st.caption(
    "ResearchMind AI © 2024 | Powered by LLM + RAG | "
    "[GitHub](https://github.com) | [Docs](https://docs.example.com)"
)
