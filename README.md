# Sports Intelligence Agent

An Agentic RAG application built for **PS-7: Agentic Sports Router**. It routes a sports question to the supplied Cricket index, Olympics index, both indexes for multi-hop comparison, or a strict no-source refusal path.

## What it demonstrates

- Groq LLM query routing when `GROQ_API_KEY` is configured, with a transparent local safety fallback for offline demos.
- Local Qdrant vector database, with one source card for every supplied spreadsheet row.
- Hybrid retrieval: local semantic vector search and BM25 keyword search are fused using Reciprocal Rank Fusion.
- Cross-dataset retrieval for comparisons, visible route stages, row-level source citations, and evidence cards.
- No-source / source-gap handling. The handout's Haryana-cricketer example is correctly refused because the cricket workbook contains no Haryana field or record.

## Run locally

Use Python 3.11 as requested by the workshop.

```powershell
cd sports-intelligence-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY for LLM routing and answer synthesis.
uvicorn server:app --reload
```

Open `http://127.0.0.1:8000`.

The first question downloads the `all-MiniLM-L6-v2` embedding model and builds a persistent local Qdrant index from 151 supplied source rows. Later requests reuse that index.

## Suggested demo queries

- `Who is Waqar Younis and what made him special?`
- `Tell me about Neeraj Chopra.`
- `Compare Wasim Akram and Neeraj Chopra.`
- `Compare a Haryana Olympian and a Haryana cricketer.`
- `Who won the FIFA World Cup in 2022?`

## Architecture

```mermaid
flowchart LR
    Q["Question"] --> R{"Groq router\nor local safety router"}
    R -->|"Cricket"| C["Cricket hybrid retriever"]
    R -->|"Olympics"| O["Olympics hybrid retriever"]
    R -->|"Both"| C
    R -->|"Both"| O
    C --> E["Citable source cards"]
    O --> E
    E --> G["Grounded Groq answer\nor extractive fallback"]
    R -->|"Unsupported"| N["No-source refusal"]
```

## Data boundaries

The application uses only the two supplied Excel datasets in `data/sports/`. It does not browse the web or rely on external sports facts. Groq is used only to route a question and synthesize an answer from retrieved evidence.


## Video demo google drive link

https://drive.google.com/file/d/1xYbdZJTMuA6rBXW4tCNmsfXAqFcsQ3S4/view?usp=sharing
