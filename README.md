# LLM-Powered Fact Checker  
### A lightweight Retrieval-Augmented Generation (RAG) system using Azure OpenAI + Elasticsearch

This project analyzes short news/social media statements, extracts a verifiable claim, retrieves trusted facts using embeddings, and verifies truthfulness using a Large Language Model.

---

## Features

✔ Extracts key claim from user text  
✔ Uses **Azure OpenAI embeddings**  
✔ Stores trusted facts in **Elasticsearch** as dense vectors  
✔ Performs **semantic similarity search**  
✔ Uses **LLM reasoning** to classify:
> True / False / Likely True / Likely False / Unverifiable

✔ Frontend built with Streamlit  
✔ Backend built with FastAPI  
✔ Clean JSON output with evidence + reasoning  

---


##  Project Structure

```
llm-fact-checker/
├── backend/
│   ├── app.py
│   ├── config/settings.py
│   ├── openai_embedding/
│   ├── elastic_search/
│   ├── fact_checker/
│   ├── data/trusted_facts.csv
│   └── scripts/index_trusted_facts.py
└── frontend/
    └── app.py
```

---

## Installation & Setup

### Clone Repository
```bash
git clone <repo-url>
cd llm-fact-checker
```

### Backend Setup
```bash
cd backend
python -m venv myenv
myenv/Scripts/activate     # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Frontend Setup
```bash
cd ../frontend
pip install -r requirements.txt
```

---

## Environment Variables

Create `.env` inside `backend/`:

```
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=text-model-name

AZURE_OPENAI_EMBED_API_KEY=your_key
AZURE_OPENAI_EMBED_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_EMBED_DEPLOYMENT=embedding-model-name

ELASTIC_SEARCH_USERNAME=elastic
ELASTIC_SEARCH_PASSWORD=your_es_password
ELASTIC_SEARCH_ENDPOINT=http://localhost:9200
FACT_CHECK_INDEX_NAME=trusted_facts
FACT_CHECK_EMBED_DIM=1536
```

---

##  Index Trusted Data (Run Once)

```bash
cd backend
python -m backend.scripts.index_trusted_facts
```

---

## Run Backend (FastAPI)

```bash
cd ..
uvicorn backend.app:app --reload
```

📌 Docs: http://localhost:8000/docs  

---

## Run Frontend (Streamlit)

```bash
cd frontend
streamlit run app.py
```

📌 UI: http://localhost:8501/

---

## Example Test Input

```
"The Indian government has announced free electricity to all farmers starting July 2025."
```

### Example Output

```json
{
  "verdict": "Likely False",
  "claim": "free electricity to all farmers",
  "evidence": ["... trusted statements ..."],
  "reasoning": "..."
}
```


