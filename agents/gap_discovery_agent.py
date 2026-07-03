"""
Research Gap Discovery Agent.

Identifies unsolved challenges, limitations, contradictions, and novel research opportunities.
"""

from core.llm_client import ResearchLLMClient


class ResearchGapAgent:
    """Discovers research gaps and recommends future work."""

    def __init__(self, llm_client: ResearchLLMClient):
        self.llm = llm_client

    def discover_gaps(self, papers: list[dict]) -> dict:
        """
        Discover research gaps from paper collection.

        Args:
            papers: List of paper dicts with limitations and challenges

        Returns:
            Dict with identified gaps and opportunities
        """
        papers_summary = "\n".join(
            [
                f"- {p.get('title')}: Limitations: {str(p.get('limitations', []))[:100]}"
                for p in papers[:20]
            ]
        )

        prompt = f"""
Analyze the following papers for research gaps:

{papers_summary}

Identify:

1. **Common Limitations** - What are the most frequently mentioned unsolved problems?
2. **Contradictions** - Where do papers disagree or have conflicting findings?
3. **Unexplored Combinations** - Novel combinations of existing techniques
4. **Scalability Issues** - Problems that don't scale to real-world scenarios
5. **Dataset Gaps** - Lack of suitable datasets for certain problems

For each gap:
- Explain why it's important
- Suggest potential solution directions
- Estimate difficulty level (easy/medium/hard)

Format as JSON.
"""

        try:
            return self.llm.generate_json(prompt, max_tokens=2500)
        except Exception as e:
            return {"error": str(e)}

    def recommend_future_work(
        self, papers: list[dict], research_area: str
    ) -> list[dict]:
        """
        Recommend specific future research projects.

        Args:
            papers: Paper collection
            research_area: Domain of research

        Returns:
            List of project recommendations
        """
        gaps_summary = "\n".join(
            [f"- {p.get('title')}" for p in papers[:15]]
        )

        prompt = f"""
Based on gaps in these papers for {research_area}:

{gaps_summary}

Recommend 5-10 specific research projects that could:
1. Address identified gaps
2. Advance the field
3. Be feasible (1-2 year PhD/postdoc projects)

For each project:
- Title
- Problem Statement (2-3 sentences)
- Proposed Approach (2-3 sentences)
- Expected Impact
- Required Resources (data, compute, etc.)
- Timeline Estimate

Format as JSON array.
"""

        try:
            result = self.llm.generate_json(prompt, max_tokens=3000)
            if isinstance(result, list):
                return result
            elif isinstance(result, dict) and "projects" in result:
                return result["projects"]
            return [result]
        except Exception:
            return []

    def analyze_bottlenecks(self, papers: list[dict]) -> dict:
        """
        Identify bottlenecks limiting progress.

        Args:
            papers: Paper collection

        Returns:
            Analysis of key bottlenecks
        """
        prompt = f"""
Analyzing {len(papers)} papers, identify the main bottlenecks preventing progress:

1. **Computational Bottlenecks** - Computing power/efficiency limits
2. **Data Bottlenecks** - Dataset availability, quality, size
3. **Methodological Bottlenecks** - Theoretical/algorithmic limitations
4. **Practical Bottlenecks** - Real-world deployment challenges
5. **Resource Bottlenecks** - Expertise, infrastructure, funding

For each bottleneck:
- What exactly is the problem?
- Why is it hard to overcome?
- Potential solutions

Format as JSON.
"""

        try:
            return self.llm.generate_json(prompt, max_tokens=2000)
        except Exception:
            return {}
