# Personalized Health Coach POC

AI-powered health coaching system using LangGraph ReAct agents, RAG, and health ontology.

## Project Structure

```
health-coach-poc/
├── src/                          # Source code
│   ├── api/                      # FastAPI server
│   │   ├── __init__.py
│   │   └── main.py              # API endpoints
│   ├── agents/                   # LangGraph agent workflow
│   │   ├── __init__.py
│   │   └── workflow.py          # ReAct agent implementation
│   ├── core/                     # Core functionality
│   │   ├── __init__.py
│   │   ├── database.py          # SQLite database operations
│   │   ├── ontology.py          # Health knowledge graph
│   │   └── rag.py               # RAG vector store setup
│   ├── ui/                       # User interfaces
│   │   ├── __init__.py
│   │   └── streamlit_app.py     # Streamlit frontend
│   ├── evaluation/               # Evaluation suite
│   │   ├── __init__.py
│   │   ├── metrics.py           # Evaluation metrics
│   │   └── visualization.py     # Chart generation
│   └── utils/                    # Utilities
│       ├── __init__.py
│       └── helpers.py           # Helper functions and tools
├── data/                         # Data storage
│   ├── kb/                       # Knowledge base (medical text files)
│   ├── health_data.db            # SQLite database (generated)
│   └── vector_store/             # FAISS index (generated)
├── outputs/                      # Generated outputs
│   ├── logs/                     # Application logs
│   │   └── health_coach.log
│   └── evaluation/               # Evaluation results
│       ├── evaluation_report.json
│       └── charts/               # Visualization charts
├── config/                       # Configuration files
│   ├── .env                      # Environment variables (git-ignored)
│   └── .env.example              # Example environment file
├── tests/                        # Tests (future)
│   └── __init__.py
├── run_api.py                    # Run FastAPI server
├── run_streamlit.py              # Run Streamlit UI
├── setup_data.py                 # Setup database and RAG
├── run_evaluation.py             # Run evaluation suite
└── requirements.txt              # Python dependencies
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Copy the example environment file and add your API key:

```bash
cp config/.env.example config/.env
```

Edit `config/.env` and add your Groq API key:
```
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Setup Data

**Important:** Download the Sleep Health dataset from Kaggle and place it in `data/sleep_health.csv`

Then run the setup script:

```bash
python setup_data.py
```

This will:
- Create the SQLite database from the CSV
- Build the FAISS vector index from knowledge base files

## Running the Application

### Option 1: FastAPI Server

```bash
python run_api.py
```

- Server runs at: http://localhost:8000
- API Docs at: http://localhost:8000/docs

### Option 2: Streamlit UI

```bash
python run_streamlit.py
```

- UI runs at: http://localhost:8501

## Running Evaluation

```bash
python run_evaluation.py
```

Results saved to:
- `outputs/evaluation/evaluation_report.json`
- `outputs/evaluation/charts/`

## Architecture

### Agent Workflow (ReAct Pattern)

1. **Analyzer Agent**: Analyzes user query and profile
2. **Retriever Agent**: Retrieves medical knowledge (RAG + Ontology)
3. **Recommender Agent**: Generates personalized recommendations

### Tech Stack

- **LLM**: Groq LLaMA 3.1 8B Instant
- **Framework**: LangChain + LangGraph
- **Embeddings**: all-MiniLM-L6-v2 (sentence-transformers)
- **Vector Store**: FAISS (CPU)
- **Database**: SQLite
- **API**: FastAPI
- **UI**: Streamlit

## Data Sources

- **User Data**: Sleep Health and Lifestyle Dataset (Kaggle)
- **Medical Knowledge**: Mayo Clinic, NIH, CDC, WHO, Harvard Health, AHA
- **Ontology**: Custom health relationships graph (25+ entities, 40+ relationships)

## Project Files (Old vs New)

| Old Location | New Location |
|-------------|--------------|
| `main.py` | `src/api/main.py` |
| `agent_workflow.py` | `src/agents/workflow.py` |
| `data_ingestion.py` | `src/core/database.py` |
| `rag_setup.py` | `src/core/rag.py` |
| `ontology.py` | `src/core/ontology.py` |
| `streamlit_app.py` | `src/ui/streamlit_app.py` |
| `evaluation.py` | `src/evaluation/metrics.py` |
| `visualization.py` | `src/evaluation/visualization.py` |
| `utils.py` | `src/utils/helpers.py` |
| `.env` | `config/.env` |
| `health_coach.log` | `outputs/logs/health_coach.log` |
| `evaluation_report.json` | `outputs/evaluation/evaluation_report.json` |
| `evaluation_charts/` | `outputs/evaluation/charts/` |

## Development

The codebase follows Python best practices:
- Modular structure with clear separation of concerns
- Package-based organization (`src/` pattern)
- Entry point scripts for easy execution
- Proper import paths using `src.module.submodule`

## License

[Your License Here]

## Contact

[Your Contact Information]
