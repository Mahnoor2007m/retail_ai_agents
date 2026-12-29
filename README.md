# Retail Intelligence: multi-agent AI system

## Setup (Windows, Python 3.11 or 3.12)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    copy .env.example .env      (then add your Groq key inside .env)
    python run_analysis.py
    streamlit run app.py
The first run needs internet: Chroma downloads the all-MiniLM-L6-v2 embedding model.

## Architecture
Query -> Manager -> Data Analyst / Classification / Knowledge (RAG) / Recommendation -> answer with sources (LangGraph).
- `src/analysis.py`: cleaning, metrics, review classification
- `src/rag.py`: paragraph chunking, embeddings, ChromaDB, cited answers
- `src/agents.py`: the five agents
- `app.py`: chat, dashboard, classified reviews

```mermaid
flowchart LR
    U[User query] --> M[Manager agent]
    M --> D[Data analyst agent]
    M --> C[Classification agent]
    M --> K[Knowledge agent]
    D --> R[Recommendation agent]
    C --> R
    K --> R
    R --> A[Combined answer with sources]
    CSV[(CSV data)] --> D
    CSV --> C
    DOCS[(Policy documents)] --> V[(ChromaDB)] --> K
```

## Method and assumptions
- 15 duplicate rows removed (5,015 to 5,000).
- Net revenue = units x price x (1 - discount%), Completed orders only.
- Classification is rule-based (keywords), because the 1,200 reviews contain only 25 distinct sentences.
  New wording may come out as "Unclassified".
- Defect rate = defect reviews / non-cancelled orders of that product.
- Priority score = 50% defect rate + 25% return rate + 25% revenue (each scaled to the maximum). The weights are our choice.
- Without a Groq key, routing uses keywords, policy answers quote the documents and recommendations are built from templates using the computed numbers and retrieved policies.
- examples.csv was used to tune the rules, so matching it is not an independent accuracy score. It is excluded from predictions.csv.

## Key results
- Highest revenue: Cooler, PKR 24,508,150
- Most and highest-rate defect complaints: Earbuds, 37 (8.79%)
- Investigate first: Earbuds, Cooler, Headphones

## Deploy (Streamlit Community Cloud)
Push to GitHub, create an app at share.streamlit.io with `app.py` as the main file, choose Python 3.12,
and add `GROQ_API_KEY = "..."` under Advanced settings > Secrets.