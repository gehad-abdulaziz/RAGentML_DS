# RAGentML_DS — Student Performance Advisor

An Agentic AI application built with **LangGraph** for a university Data Science course project. One LLM agent understands a student's request, chooses among three tools, processes their results, and writes a grounded final answer.

> **Disclaimer:** This project provides **educational advice only**. It is not medical, psychological, legal or financial advice, and its predictions are estimates from a small dataset.

## 1. Project overview and architecture

Three independent tools (each works on its own):

| Tool | Function | Backend |
|------|----------|---------|
| ML regression | `predict_performance(features: dict)` | scikit-learn model in `models/` |
| Vector search | `search_documents(query: str, k: int = 3)` | ChromaDB (`chroma_db/`) |
| Graph query | `query_graph(query_type: str, params: dict)` | Neo4j |

Details: [docs/architecture.md](docs/architecture.md) ([architecture.png](docs/architecture.png)) · Tool contracts: [docs/contracts.md](docs/contracts.md) · Data sources: [docs/data_sources.md](docs/data_sources.md)

```mermaid
flowchart TD
    U([User]) --> IG[input_guard]
    IG -- "blocked" --> END1((END))
    IG --> AG[agent - LLM decides]
    AG -- "tool calls" --> TL[tools - safe_tool_call]
    TL -- "iteration < 5" --> AG
    TL -- "iteration >= 5" --> FF[final_force]
    AG -- "no tool calls" --> OG[output_guard]
    FF --> OG
    OG --> END2((END))
    TL --> ML[predict_performance]
    TL --> RAG[search_documents]
    TL --> KG[query_graph]
```

## 2. Prerequisites and installation

- Python 3.10+
- Docker (for Neo4j)
- A local LLM via [Ollama](https://ollama.com) (default): `ollama pull qwen3:4b`. Other providers (openai / anthropic / google) can be selected in `.env` with `LLM_PROVIDER` and `LLM_API_KEY`

```bash
git clone https://github.com/gehad-abdulaziz/RAGentML_DS.git
cd RAGentML_DS
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# edit .env: LLM_PROVIDER (default ollama), LLM_MODEL, NEO4J_*, CHROMA_PATH
```

Never commit `.env`.

## 3. Running Neo4j and seeding it

```bash
docker compose up -d
python -m src.graphdb.seed_graph
```

Neo4j browser: http://localhost:7474

## 4. Building the vector DB and training the model

Download `StudentPerformanceFactors.csv` from [Kaggle](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) into `data/raw/` before running `prepare_data`:

```bash
python -m src.vectordb.build_index
python -m src.ml.prepare_data
python -m src.ml.train_model
```

## 5. Running each tool independently

```bash
python -m src.tools.ml_tool       # ML prediction example
python -m src.tools.vector_tool   # semantic search example
python -m src.tools.graph_tool    # graph query example
```

Or from Python:

```python
from src.tools.ml_tool import predict_performance
predict_performance({"Hours_Studied": 20, "Attendance": 90, "Sleep_Hours": 7})
```

### Running the agent CLI

```bash
python -m src.app.cli
```

### Running the Full-Stack Interactive Web Dashboard 🎓✨

```bash
python -m src.web.app
```
Then navigate to: **http://127.0.0.1:8000** for the personalized student portal (with SQLite authentication, student profile memory, live What-If sliders, and tool tracking).

## 6. Agent behavior

- **5-iteration limit:** the loop never exceeds `MAX_ITERATIONS = 5` (`src/config.py`). It is a maximum, not 5 fixed calls.
- **Each iteration:** the LLM analyzes the request and previous results, then picks one action: call a tool, ask the user for missing info, or give the final answer.
- **Early stop:** the agent stops as soon as it has enough information.
- **Missing info:** the agent asks the user instead of guessing values.
- **What-if scenarios:** e.g. changing study hours calls the ML tool multiple times and compares results.
- **Iterations exhausted:** the final answer states what was found and what is unresolved.
- **Grounding:** the middleware checks numeric claims against available tool results and logs warnings for unsupported scores. A warning is detection, not a guarantee that the unsupported claim is blocked or corrected.
- **Error handling:** tools return `{"status": "error", "error": "..."}` instead of raising; invalid inputs and tool errors never crash the agent.
- **Logging format:** newline-delimited JSON (JSONL). Each event records a timestamp, event type, and relevant iteration, action, tool, input/output, user, and session fields. Events are written to the console and `logs/agent.log`:
  ```json
  {"ts": "2026-12-07T20:04:30", "event": "iteration", "iteration": 1, "action": "call_tool", "reasoning": null, "tool": "predict_performance", "input": {"features": {"Hours_Studied": 15}}, "output": {"status": "ok", "data": {"prediction": 68.0}}, "user_id": "anonymous", "session_id": "default"}
  ```

## 7. Running tests

```bash
pytest -v
pytest tests/test_ml_tool.py -v | tee logs/ml_tool_tests.log
```

Test scenarios: [tests/scenarios.md](tests/scenarios.md). Saved test logs (tool calls and agent responses) live in `logs/`.

## 8. Team and branch workflow

Summary (full rules in [CONTRIBUTING.md](CONTRIBUTING.md), ownership in [docs/team_split.md](docs/team_split.md)):

- `main` is protected (final only); `develop` is the integration branch.
- Each member works on their own `feature/*` branch created from `develop` and opens a PR into `develop` with one review from another member.
- Never commit `.env` or API keys.

| Branch | Owner | Files owned | Merges into |
|--------|-------|-------------|-------------|
| `feature/ml-tool` | Member 1 | `src/ml/`, `src/tools/ml_tool.py`, `models/`, `data/raw/`, `data/processed/`, `tests/test_ml_tool.py` | `develop` |
| `feature/rag-ingestion` | Member 2 | `data/documents/`, `src/vectordb/build_index.py` | `develop` |
| `feature/rag-retrieval` | Member 3 | `src/tools/vector_tool.py`, `tests/test_vector_tool.py` | `develop` |
| `feature/graph-tool` | Member 4 | `src/graphdb/`, `src/tools/graph_tool.py`, `data/graph_seed/`, `docker-compose.yml`, `tests/test_graph_tool.py` | `develop` |
| `feature/agent-core` | Member 5 | `src/agent/state.py`, `src/agent/nodes.py`, `src/agent/graph.py`, `docs/architecture.md` | `develop` |
| `feature/agent-interface` | Member 6 | `src/tools/__init__.py`, `src/tools/mock_tools.py`, `src/agent/prompts.py`, `src/agent/logger.py`, `src/app/cli.py`, `src/config.py`, `tests/test_agent.py`, `tests/scenarios.md`, `logs/` | `develop` |

## 9. Member sections

Each member fills in **only their own section** (what they built, how to run it, design decisions, known limitations).

### Member 1 — ML tool (Ahmed Mohamed Asran)

Implemented the academic performance prediction pipeline and tool interface.
- **Model:** Compared Linear Regression, Random Forest, and Extra Trees Regressor using 5-fold CV and train/val/test splits (70/15/15). The best model is serialized to `models/model.joblib`.
- **Pipeline:** Built full scikit-learn `ColumnTransformer` with median imputation, `StandardScaler`, and categorical encoders.
- **Tool:** Created `predict_performance(features)` in `src/tools/ml_tool.py` adhering to the tool contract (`status`, `prediction`, `unit`, `inputs_used`). The tool never raises and validates numeric ranges and categories.
- **Execution:**
  ```bash
  python -m src.ml.prepare_data
  python -m src.ml.train_model
  python -m src.tools.ml_tool
  pytest tests/test_ml_tool.py -v
  ```

### Member 2 — RAG ingestion (Noha Ahmed)

Implemented the document ingestion pipeline for the Student Performance Advisor project.

**Documents:**
- Prepared 9 educational PDF guides covering academic performance, mathematics, programming, time management, exam preparation, memory and learning, note-taking, motivation, and feedback and goal setting.
- Stored the PDF files in `data/documents/`.

**Implementation:**
- Loaded PDF files and extracted their text page by page using `PyPDFLoader`.
- Split the extracted text into chunks using `RecursiveCharacterTextSplitter`.
- Used a chunk size of 500 tokens and an overlap of 80 tokens.
- Generated multilingual embeddings using `paraphrase-multilingual-MiniLM-L12-v2`.
- Stored the chunks, embeddings, and metadata in ChromaDB.
- Added metadata for each chunk, including its source filename, title, category, page number, and chunk ID.
- Used the shared ChromaDB configuration from `src/config.py`.

**How to build the vector database:**

Run the following command from the project root:

```bash
python -m src.vectordb.build_index
```

**Database configuration:**
- Collection name: `study_guides`
- Database path: `chroma_db/` (configurable through `CHROMA_PATH`).

**Testing:**
- Successfully indexed the prepared PDF documents.
- Generated 43 chunks from 41 extracted PDF pages.
- Verified that the chunks were stored in the `study_guides` collection.
- Tested semantic retrieval using both English and Arabic queries.

**Known limitation:**
- Initial retrieval tests showed stronger ranking for English queries than for some Arabic queries. Further retrieval evaluation and optimization may improve Arabic search results.
### Member 3 — RAG retrieval (Samir Ahmed)

Implemented `search_documents(query, k=3)` in `src/tools/vector_tool.py`. It searches the `study_guides` ChromaDB collection built by Member 2.

**How it works:**
- The query is embedded with the same model as the index (`paraphrase-multilingual-MiniLM-L12-v2`, normalised), so English and Arabic queries share one vector space.
- Chroma returns cosine distance. The tool returns `score = 1 - distance` (cosine similarity, higher = more relevant), best first.
- Each result has `text`, `source`, `title`, `page`, `chunk_id` and `score`, all taken from the chunk metadata.

**How to run:**

```bash
python -m src.vectordb.build_index                          # once (Member 2); needs internet for the model
python -m src.tools.vector_tool                             # demo, no agent needed
pytest tests/test_vector_tool.py -v -rs | tee logs/vector_tool_tests.log
```

**Design decisions:**
- Never raises. Every failure returns `{"status": "error", "error": ...}` with a message that says what to fix.
- A missing index is reported, not silently created: the tool checks for `chroma.sqlite3` before opening the database.
- The embedding model is loaded once and reused. Its import is deferred, so importing the module stays cheap.
- `EMBEDDING_MODEL_NAME` is repeated in this file, and a test checks it matches `build_index.py`, so queries and chunks cannot use different models.
- Input limits: `k` from 1 to 10; query at most 1000 characters.

**Tests:**
- 30 unit tests. They need no model: they use a small Chroma index with known vectors and a fake query embedder, so the expected ranking is exact.
- 16 retrieval-quality tests: 8 English and 8 Arabic questions, each checking that the expected study guide is in the top 3 results. They skip with a reason when the index or model is missing.

**Status and known limitations:**
- All 30 unit tests and 16 retrieval-quality tests (8 English, 8 Arabic) pass when the cached `paraphrase-multilingual-MiniLM-L12-v2` embedding model is available (they skip cleanly if offline without cache).
- Arabic questions against English guides are cross-lingual retrieval, the case Member 2 flagged as weaker.
- Ranking is pure embedding similarity. There is no keyword (hybrid) search or reranking.

### Member 4 — Graph tool (Hania Zaher)

**What I built:** a Neo4j knowledge graph (55 nodes, 136 relationships) of subjects, courses, topics,
prerequisites, study strategies and learning resources, plus the `query_graph` tool.

**Files:** `src/graphdb/schema.cypher`, `src/graphdb/seed_graph.py`, `src/graphdb/check_links.py`,
`src/tools/graph_tool.py`, `data/graph_seed/*.csv`, `docker-compose.yml`, `tests/test_graph_tool.py`.

**How to run:**
```bash
docker compose up -d                       # start Neo4j (wait ~30 s the first time)
python -m src.graphdb.seed_graph --reset   # clear the graph, then create constraints, nodes and relationships
python -m src.tools.graph_tool             # try all query types without the agent
python -m pytest tests/test_graph_tool.py -v | tee logs/graph_tool_tests.log
```
**graphs**


<img width="994" height="625" alt="visualisation (2)" src="https://github.com/user-attachments/assets/3c00ac01-5100-4be9-85a2-ac82be9d6910" />
<img width="994" height="625" alt="visualisation (1)" src="https://github.com/user-attachments/assets/2ceb2876-1000-4c90-928f-ca25e6645228" />


**Design decisions:**
- Fixed set of 6 query types, each with ONE parameterized Cypher statement (no string formatting -> no Cypher injection).
- `MERGE` + uniqueness constraints -> seeding is idempotent. `--reset` clears the graph first (needed after removing rows from the CSVs).
- The seed script validates every CSV reference first, so a typo can't silently drop a relationship.
- Topic and strategy names come from the PDFs, so the agent can use graph names as search queries in the vector DB.
- Case-insensitive matching, because the LLM may write "calculus i".
- Prerequisite queries follow chains (`*1..5`) and return a `distance`.
- Tool never raises: all failures (bad input, Neo4j down) return `{"status": "error", ...}`; unknown entity returns `ok` with `rows: []`.

**Known limitations:** small hand-made graph; course codes are fictional; only Python-based programming resources.

### Member 5 — Agent core (LangGraph) (Ahmed Mohamed Asran / Gehad Abdulaziz)

Implemented the state graph and decision control loop using LangGraph.
- **State definition:** Built `AgentState` containing `messages` (with `add_messages` reducer), `tool_results`, `iteration` counter, identity/memory context, and guardrail state.
- **Nodes & Flow:** Created `input_guard_node`, `agent_node`, `tools_node`, `final_force_node`, and `output_guard_node` in `src/agent/nodes.py`.
- **Graph Routing:** Configured conditional edges in `src/agent/graph.py` enforcing:
  - `input_guard`: blocked -> `END`, valid -> `agent`
  - `agent`: tool calls -> `tools`, no tool calls -> `output_guard`
  - `tools`: `iteration < 5` -> `agent`, `iteration >= 5` -> `final_force` -> `output_guard` -> `END`
- **Verification:** Tested loop boundaries, early stopping, guardrails, and error recovery in `tests/test_agent.py`.

### Member 6 — Agent interface (Gehad Abdulaziz)

Built the peripheral infrastructure and user interface.
- **Tool Registry:** Wrapped tools as LangChain `StructuredTool` with Pydantic validation schemas in `src/tools/__init__.py`.
- **Mocks:** Created deterministic mocks in `src/tools/mock_tools.py` for parallel development and CI testing.
- **Prompts & Guardrails:** Designed anti-hallucination system prompt in `src/agent/prompts.py` enforcing tool grounding and citations.
- **Logging:** Structured logging per iteration to console and `logs/agent.log` with sensitive key masking.
- **CLI:** Interactive terminal interface in `src/app/cli.py` with multi-turn conversation memory and educational disclaimer.
