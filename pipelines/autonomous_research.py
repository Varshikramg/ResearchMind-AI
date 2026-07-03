"""
Autonomous Research Pipeline.

Orchestrates multiple agents to execute full research analysis workflow.
"""

from core.llm_client import ResearchLLMClient
from agents.doc_understanding_agent import DocumentUnderstandingAgent
from agents.literature_review_agent import LiteratureReviewAgent
from agents.trend_analysis_agent import TrendAnalysisAgent
from agents.gap_discovery_agent import ResearchGapAgent


class AutonomousResearchPipeline:
    """
    Orchestrates the multi-agent research analysis workflow.

    Flow:
    1. Document Understanding - Analyze each paper
    2. Literature Review - Synthesize findings
    3. Trend Analysis - Identify patterns
    4. Research Gap Discovery - Find opportunities
    5. Report Generation - Compile results
    """

    def __init__(self, llm_client: ResearchLLMClient):
        self.llm = llm_client
        self.doc_agent = DocumentUnderstandingAgent(llm_client)
        self.review_agent = LiteratureReviewAgent(llm_client)
        self.trend_agent = TrendAnalysisAgent(llm_client)
        self.gap_agent = ResearchGapAgent(llm_client)

    def analyze_papers(self, papers_data: list[dict]) -> list[dict]:
        """
        Phase 1: Analyze individual papers.

        Args:
            papers_data: List of paper dicts with title, abstract, chunks

        Returns:
            List of analysis results
        """
        analyses = []
        for paper in papers_data[:20]:  # Limit to 20 papers for cost
            try:
                analysis = self.doc_agent.analyze_paper(
                    title=paper.get("title", ""),
                    abstract=paper.get("abstract", ""),
                    chunks=paper.get("chunks", []),
                )
                analysis["title"] = paper.get("title")
                analysis["paper_id"] = paper.get("paper_id")
                analyses.append(analysis)
            except Exception as e:
                print(f"Error analyzing paper: {e}")
                continue

        return analyses

    def generate_literature_review(
        self, papers_data: list[dict], research_area: str
    ) -> dict:
        """
        Phase 2: Generate literature review.

        Args:
            papers_data: List of analyzed papers
            research_area: Topic area

        Returns:
            Literature review sections
        """
        try:
            review = self.review_agent.generate_review(
                papers_data=papers_data,
                research_area=research_area,
                max_papers=20,
            )
            return review
        except Exception as e:
            return {"error": str(e)}

    def analyze_trends(self, papers_data: list[dict]) -> dict:
        """
        Phase 3: Analyze research trends.

        Args:
            papers_data: Paper collection

        Returns:
            Trend analysis results
        """
        try:
            trends = self.trend_agent.analyze_trends(papers=papers_data)
            return trends
        except Exception as e:
            return {"error": str(e)}

    def discover_research_gaps(self, papers_data: list[dict], research_area: str) -> dict:
        """
        Phase 4: Discover research gaps and recommend future work.

        Args:
            papers_data: Paper collection
            research_area: Research area

        Returns:
            Dict with gaps and recommendations
        """
        try:
            gaps = self.gap_agent.discover_gaps(papers=papers_data)
            future_work = self.gap_agent.recommend_future_work(
                papers=papers_data, research_area=research_area
            )

            return {
                "gaps": gaps,
                "future_work": future_work,
            }
        except Exception as e:
            return {"error": str(e)}

    def run_full_analysis(
        self,
        papers_data: list[dict],
        research_area: str,
    ) -> dict:
        """
        Execute complete research analysis pipeline.

        Args:
            papers_data: List of papers with title, abstract, chunks
            research_area: Research area/topic

        Returns:
            Complete analysis report
        """
        print(f"Starting autonomous research analysis for: {research_area}")

        # Phase 1: Analyze papers
        print("Phase 1: Analyzing individual papers...")
        paper_analyses = self.analyze_papers(papers_data)

        # Phase 2: Literature review
        print("Phase 2: Generating literature review...")
        literature_review = self.generate_literature_review(
            papers_data=paper_analyses,
            research_area=research_area,
        )

        # Phase 3: Trends
        print("Phase 3: Analyzing trends...")
        trends = self.analyze_trends(papers_data=papers_data)

        # Phase 4: Gaps and Future Work
        print("Phase 4: Discovering research gaps...")
        gaps_and_future = self.discover_research_gaps(
            papers_data=papers_data,
            research_area=research_area,
        )

        # Compile report
        report = {
            "research_area": research_area,
            "total_papers_analyzed": len(papers_data),
            "paper_analyses": paper_analyses,
            "literature_review": literature_review,
            "trends": trends,
            "research_gaps": gaps_and_future.get("gaps", {}),
            "future_work_recommendations": gaps_and_future.get("future_work", []),
        }

        print("Analysis complete!")
        return report
