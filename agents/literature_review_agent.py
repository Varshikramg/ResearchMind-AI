"""
Literature Review Agent.

Generates structured, publication-style literature reviews from paper collection.
"""

from core.llm_client import ResearchLLMClient


class LiteratureReviewAgent:
    """Generates comprehensive literature reviews."""

    def __init__(self, llm_client: ResearchLLMClient):
        self.llm = llm_client

    def generate_review(
        self,
        papers_data: list[dict],
        research_area: str,
        max_papers: int = 20,
    ) -> dict:
        """
        Generate a literature review.

        Args:
            papers_data: List of paper analysis dicts with title, abstract, summary
            research_area: Topic/research area
            max_papers: Max papers to include

        Returns:
            Literature review sections
        """
        # Prepare summary of papers
        papers_summary = "\n".join(
            [
                f"- {p.get('title', 'Unknown')}: {p.get('summary', p.get('abstract', ''))[:200]}"
                for p in papers_data[:max_papers]
            ]
        )

        prompt = f"""
Generate a comprehensive literature review for the research area: {research_area}

Based on these papers:
{papers_summary}

Create a literature review with:

1. **Introduction** (2-3 paragraphs on the research area importance)

2. **Historical Context** (1-2 paragraphs on how the field evolved)

3. **Current State of Art** (2-3 paragraphs on recent advances)

4. **Methodological Approaches** (2-3 paragraphs on common methods)

5. **Open Challenges** (2-3 paragraphs on unresolved problems)

6. **Future Directions** (2 paragraphs on potential research directions)

Format as JSON with keys: introduction, historical_context, current_sota, methodologies, challenges, future_directions
"""

        try:
            result = self.llm.generate_json(prompt, max_tokens=3000)
            return result
        except Exception as e:
            return {"error": str(e)}

    def compare_papers(
        self,
        paper_list: list[dict],
        comparison_metric: str = "accuracy",
    ) -> dict:
        """
        Compare multiple papers on a specific metric.

        Args:
            paper_list: List of papers with title and results
            comparison_metric: What to compare on

        Returns:
            Comparison table and analysis
        """
        papers_str = "\n".join(
            [
                f"- {p.get('title')}: {p.get('results', {}).get(comparison_metric, 'N/A')}"
                for p in paper_list
            ]
        )

        prompt = f"""
Compare the following papers on {comparison_metric}:

{papers_str}

Provide:
1. Comparison Table (CSV format)
2. Best Performer and Why
3. Performance Trends
4. Key Differences in Approaches

Format as JSON.
"""

        try:
            return self.llm.generate_json(prompt)
        except Exception:
            return {}

    def summarize_collection(self, papers: list[dict]) -> str:
        """Generate a brief summary of paper collection."""
        titles = [p.get("title", "Unknown") for p in papers[:10]]
        titles_str = "\n".join([f"- {t}" for t in titles])

        prompt = f"""
Summarize the following collection of papers in 2-3 paragraphs:

{titles_str}

Focus on the main research themes, common methodologies, and overall contributions.
"""

        try:
            return self.llm.generate(prompt)
        except Exception:
            return "Summary generation failed"
