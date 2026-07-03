# ResearchMind AI — Autonomous Research Scientist Assistant

An enterprise-grade AI research assistant that automates the analysis of research papers, generates literature reviews, identifies research trends, discovers research gaps, and recommends future research directions.

**Key Features:**
- 📤 **Multi-Paper Ingestion**: Upload 2-20+ research papers (PDFs)
- 🧠 **Intelligent Document Processing**: Extract text, metadata, section-aware chunking
- 🔍 **Hybrid Retrieval**: Dense (embeddings) + Sparse (BM25) search with re-ranking
- 📚 **Literature Review Generator**: Automated, publication-style reviews
- 📈 **Trend Analysis**: Identify emerging techniques, popular architectures, datasets
- 🔎 **Research Gap Discovery**: Uncover limitations, contradictions, novel opportunities
- 💡 **Future Work Recommendations**: AI-suggested research project ideas
- 📊 **Visualizations**: Publication-quality charts and dashboards

---

## Project Architecture

```
research_mind_ai/
├── streamlit_app.py                 # Main Streamlit UI
├── requirements.txt                 # Dependencies
├── .env / .env.example             # Configuration
├── .streamlit/config.toml           # Streamlit theme
│
├── core/                            # Core data processing
│   ├── document_processor.py        # PDF extraction, chunking, metadata
│   ├── embeddings.py                # Embedding generation (sentence-transformers)
│   ├── vector_store.py              # FAISS vector database
│   ├── retriever.py                 # Hybrid retrieval (dense + sparse)
│   └── llm_client.py                # Multi-provider LLM client
│
├── agents/                          # AI agents for research tasks
│   ├── doc_understanding_agent.py   # Analyzes individual papers
│   ├── literature_review_agent.py   # Generates literature reviews
│   ├── trend_analysis_agent.py      # Identifies research trends
│   ├── gap_discovery_agent.py       # Discovers research gaps
│   └── method_comparison_agent.py   # Compares methodologies
│
├── pipelines/                       # Multi-agent orchestration
│   ├── autonomous_research.py       # Main research pipeline
│   └── qa_pipeline.py               # Question-answering pipeline
│
├── components/                      # UI components
│   ├── charts.py                    # Plotly visualizations
│   └── sections.py                  # Streamlit renderers
│
├── utils/                           # Utilities
│   ├── citation_manager.py          # Citation formatting (APA/IEEE)
│   └── eval_metrics.py              # Evaluation metrics
│
└── data/                            # Local storage
    ├── uploaded_papers/             # Uploaded PDF files
    └── faiss_index/                 # Vector database index
```

---

## Tech Stack

### Frontend
- **Streamlit** — Interactive UI framework

### Backend & Processing
- **FastAPI** (optional) — REST API for scalability
- **LangChain / LangGraph** — Agent orchestration
- **Sentence-Transformers** — Dense embeddings (BGE model)

### Vector & Search
- **FAISS** — Fast similarity search
- **BM25** — Sparse keyword search
- **Cross-Encoder** — Re-ranking

### LLM & Reasoning
- **Claude** (Anthropic) — High-quality reasoning
- **DeepSeek** (via OpenRouter) — Cost-effective, performant
- **Grok / Gemini / GPT-4** (via OpenRouter)

### Data Processing
- **pdfplumber** — PDF extraction
- **PyPDF2** — PDF manipulation
- **python-docx** — DOCX report generation

### Visualization
- **Plotly** — Interactive charts
- **Matplotlib** — Static visualizations
- **Pandas** — Data manipulation

### Storage
- **FAISS Index** — Embeddings storage
- **PostgreSQL** (optional) — Metadata and results

---

## Installation

### 1. Clone and Setup

```bash
git clone <repo>
cd research_mind_ai
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure `.env` File

Copy `.env.example` to `.env` and add your API keys:

```env
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=sk-or-v1-your-key-here
OPENROUTER_MODEL=deepseek/deepseek-chat-v3-0324
```

Or use Anthropic Claude:

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-your-key-here
CLAUDE_MODEL=claude-sonnet-4-6
```

### 5. Run the App

```bash
streamlit run streamlit_app.py
```

Then open your browser to **http://localhost:8501**

---

## How to Use

### Workflow

1. **Tab 1 - Upload & Process**
   - Upload 2-20 research papers (PDF format)
   - System extracts text, creates embeddings
   - Papers are indexed in FAISS

2. **Tab 2 - Individual Analysis**
   - AI analyzes each paper
   - Extracts: methodology, results, limitations, novelty score
   - Generates insights per paper

3. **Tab 3 - Literature Review**
   - AI synthesizes all papers
   - Generates: introduction, related work, current SOTA, challenges, future directions
   - Publication-ready review text

4. **Tab 4 - Trends & Gaps**
   - **Trends**: Emerging techniques, popular architectures, datasets
   - **Gaps**: Common limitations, contradictions, unexplored combinations

5. **Tab 5 - Future Work**
   - AI recommends specific research projects
   - Each project includes: problem statement, approach, impact, resources, timeline

---

## API Keys

### Option A: OpenRouter (Recommended)

1. Go to **https://openrouter.ai**
2. Sign up → Create account
3. Go to **Keys** section → Create new key
4. Add credits (minimum $5)
5. Paste key in `.env`:
   ```env
   OPENROUTER_API_KEY=sk-or-v1-...
   ```

### Option B: Anthropic Claude

1. Go to **https://console.anthropic.com**
2. Sign up → Create account
3. Add payment method → Set up billing
4. Go to **Settings → API Keys → Create Key**
5. Paste key in `.env`:
   ```env
   ANTHROPIC_API_KEY=sk-ant-...
   LLM_PROVIDER=anthropic
   ```

---

## Features in Detail

### Document Processing
- **PDF Text Extraction**: Handles both text-based and scanned PDFs
- **Smart Chunking**: Semantic + section-aware chunking with overlap
- **Metadata Extraction**: Title, authors, abstract, keywords, year, DOI
- **Section Detection**: Identifies abstract, methodology, results, conclusion

### Intelligent Retrieval
```python
retriever = HybridRetriever(vector_store, embedding_gen)

# Dense search (embeddings)
dense_results = retriever.dense_search(query, top_k=10)

# Sparse search (BM25)
sparse_results = retriever.sparse_search(query, top_k=10)

# Hybrid (combined)
hybrid_results = retriever.hybrid_search(query, top_k=10)
```

### Multi-Agent Orchestration
```python
pipeline = AutonomousResearchPipeline(llm_client)

# Full analysis workflow
report = pipeline.run_full_analysis(papers_data, research_area)
# Returns: paper analyses, literature review, trends, gaps, future work
```

---

## Performance & Limitations

### Strengths
✅ Handles 20+ papers efficiently
✅ High-quality analysis with Claude/Gemini
✅ Hybrid retrieval reduces hallucinations
✅ Publication-ready outputs
✅ Scalable to enterprise deployments

### Limitations
⚠️ Requires valid API key + credits
⚠️ PDF parsing may fail on poorly scanned documents
⚠️ LLM costs scale with paper quantity
⚠️ First analysis run takes 2-5 minutes (depending on paper count & LLM)

---

## Advanced Usage

### Custom LLM Providers

Edit `core/llm_client.py` to add new providers:

```python
def _call_custom_provider(self, prompt: str, max_tokens: int) -> str:
    # Your implementation
    pass
```

### Custom Agents

Create new agents in `agents/` directory:

```python
class CustomAnalysisAgent:
    def __init__(self, llm_client):
        self.llm = llm_client
    
    def analyze(self, papers):
        # Your analysis logic
        pass
```

### Batch Processing

For enterprise deployments, use FastAPI:

```python
# (Optional) api.py
from fastapi import FastAPI
app = FastAPI()

@app.post("/analyze")
async def analyze_papers(papers: list):
    pipeline = AutonomousResearchPipeline(...)
    return pipeline.run_full_analysis(...)
```

Then deploy with Docker:
```bash
docker build -t research-mind .
docker run -p 8000:8000 research-mind
```

---

## Evaluation Metrics

The system evaluates quality using:

- **Retrieval Precision** — Relevant chunks retrieved first
- **Faithfulness** — Citations match source text
- **Novelty** — Gap analysis identifies truly new ideas
- **Coherence** — Generated text is well-structured
- **Citation Accuracy** — All claims sourced correctly

---

## Troubleshooting

### "API key not configured"
→ Make sure your `.env` file has a valid key for the selected provider

### "PDF parsing failed"
→ Try uploading a different PDF, check if file is corrupted

### "LLM response was invalid JSON"
→ Reduce `max_tokens` or try a different model

### "Out of memory"
→ Process fewer papers at once (reduce `max_papers` in `.env`)

### "FAISS index not found"
→ Normal on first run; system creates index automatically

---

## Contributing

We welcome contributions! Areas to improve:

- [ ] Support for arXiv/DOI direct imports
- [ ] Real-time streaming of analysis results
- [ ] Knowledge graph generation from papers
- [ ] Multi-modal understanding (tables, figures, equations)
- [ ] Voice-based research querying
- [ ] Integration with academic databases
- [ ] Collaborative research mode

---

## License

MIT License — See LICENSE file

---

## Citation

If you use ResearchMind AI in your research, please cite:

```bibtex
@software{researchmind2024,
  title={ResearchMind AI: Autonomous Research Scientist Assistant},
  author={Your Name},
  year={2024},
  url={https://github.com/...}
}
```

---

## Support

- 📧 Email: support@example.com
- 💬 Discord: [Join Community](https://discord.gg/...)
- 🐛 Issues: [GitHub Issues](https://github.com/...)
- 📖 Documentation: [Full Docs](https://docs.example.com)

---

**Made with ❤️ by the ResearchMind team**
