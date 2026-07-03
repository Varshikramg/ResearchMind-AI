"""
Document Understanding Agent.

Extracts key insights, methodologies, results, and contributions from papers.
"""

from core.llm_client import ResearchLLMClient


class DocumentUnderstandingAgent:
    """Understands and summarizes research papers."""

    def __init__(self, llm_client: ResearchLLMClient):
        self.llm = llm_client

    def analyze_paper(
        self, title: str, abstract: str, chunks: list[str]
    ) -> dict:
        """
        Analyze a paper and extract key information.

        Args:
            title: Paper title
            abstract: Paper abstract
            chunks: List of paper text chunks

        Returns:
            Dict with analysis results
        """
        # Combine chunks for analysis
        full_context = "\n\n".join(chunks[:5])  # Use first 5 chunks

        prompt = f"""
Analyze the following research paper and extract key information:

Title: {title}

Abstract:
{abstract}

Key Sections:
{full_context}

Extract and provide:
1. Main Contribution (2-3 sentences)
2. Methodology (2-3 sentences)
3. Key Results (2-3 bullet points)
4. Limitations (2-3 bullet points)
5. Novelty Score (1-10)

Format as JSON:
{{
    "main_contribution": "...",
    "methodology": "...",
    "key_results": ["...", "..."],
    "limitations": ["...", "..."],
    "novelty_score": 8
}}
"""

        try:
            result = self.llm.generate_json(prompt)
            return result
        except Exception as e:
            return {
                "main_contribution": "Could not analyze",
                "methodology": str(e),
                "key_results": [],
                "limitations": [],
                "novelty_score": 5,
            }

    def extract_methodology(self, paper_chunks: list[str]) -> dict:
        """Extract methodology details from paper."""
        context = "\n\n".join(paper_chunks[:8])

        prompt = f"""
From the following research paper sections, extract methodology details:

{context}

Provide:
1. Method Name
2. Approach (brief description)
3. Models/Algorithms Used
4. Datasets Used
5. Hyperparameters (if mentioned)

Format as JSON.
"""

        try:
            return self.llm.generate_json(prompt)
        except Exception:
            return {}

    def extract_results(self, paper_chunks: list[str]) -> dict:
        """Extract experimental results."""
        context = "\n\n".join(paper_chunks[:10])

        prompt = f"""
Extract the main experimental results from:

{context}

List:
1. Metrics reported (accuracy, F1, etc.)
2. Baselines compared against
3. Best performance achieved
4. Key findings

Format as JSON.
"""

        try:
            return self.llm.generate_json(prompt)
        except Exception:
            return {}
