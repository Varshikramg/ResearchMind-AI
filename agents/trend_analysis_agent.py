"""
Trend Analysis Agent.

Identifies emerging techniques, popular architectures, datasets, and research trends.
"""

from core.llm_client import ResearchLLMClient


class TrendAnalysisAgent:
    """Analyzes research trends and emerging patterns."""

    def __init__(self, llm_client: ResearchLLMClient):
        self.llm = llm_client

    def analyze_trends(self, papers: list[dict], years: list[int] = None) -> dict:
        """
        Analyze trends across paper collection.

        Args:
            papers: List of paper dicts
            years: Optional list of publication years

        Returns:
            Trend analysis dict
        """
        papers_summary = "\n".join(
            [f"- {p.get('title')}" for p in papers[:30]]
        )

        prompt = f"""
Analyze the following research papers for trends:

{papers_summary}

Identify and list:

1. **Emerging Techniques** - New methods/approaches gaining traction (3-5 items)
2. **Popular Architectures** - Most commonly used models (3-5 items)
3. **Key Datasets** - Most frequently used datasets (3-5 items)
4. **Growing Research Areas** - Fields expanding rapidly (3-5 items)
5. **Declining Areas** - Fields losing interest (2-3 items)
6. **Cross-Disciplinary Trends** - Techniques moving between fields (2-3 items)

For each, provide brief explanation of why it's trending.

Format as JSON.
"""

        try:
            return self.llm.generate_json(prompt, max_tokens=2000)
        except Exception as e:
            return {"error": str(e)}

    def identify_paradigm_shifts(self, papers: list[dict]) -> dict:
        """
        Identify major paradigm shifts in the research area.

        Args:
            papers: Collection of papers

        Returns:
            Analysis of major shifts
        """
        prompt = f"""
Based on {len(papers)} papers in this research area, identify:

1. Major Paradigm Shifts (how thinking/approaches changed)
2. Catalytic Papers or Events (what caused shifts)
3. Before/After Comparisons
4. Impact on Practice

Papers analyzed: {', '.join(p.get('title', 'Unknown')[:40] for p in papers[:5])}...

Format as JSON with detailed explanations.
"""

        try:
            return self.llm.generate_json(prompt, max_tokens=2000)
        except Exception:
            return {}

    def predict_future_direction(self, papers: list[dict]) -> str:
        """
        Predict likely future directions in the field.

        Args:
            papers: Paper collection

        Returns:
            Prediction narrative
        """
        titles = [p.get('title') for p in papers[:15]]

        prompt = f"""
Based on recent trends in these papers:

{chr(10).join([f'- {t}' for t in titles])}

What are the most likely future research directions for the next 2-3 years?

Consider:
- Unsolved problems
- Emerging methodologies
- Computational/resource constraints
- Real-world applications

Provide 3-4 specific predictions with reasoning.
"""

        try:
            return self.llm.generate(prompt, max_tokens=1500)
        except Exception:
            return "Could not generate prediction"
