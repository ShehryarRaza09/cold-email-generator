# AI-Powered Cold Email Generator

A sophisticated tool that automates personalized cold email creation for job applications using AI, ChromaDB, LangChain, and Streamlit.

## 🎯 Features

- **AI-Powered Email Generation**: Creates personalized, professional cold emails using Llama 3 models served by Groq
- **Portfolio Retrieval**: Uses ChromaDB for efficient semantic search through your portfolio
- **Dynamic Matching**: Automatically finds the most relevant portfolio items for each job description
- **Interactive UI**: User-friendly Streamlit interface with real-time generation
- **Portfolio Management**: Add, view, and search through your portfolio items
- **Multiple Export Options**: Copy to clipboard or download generated emails

## 🏗️ Architecture

```
Job description ──► Sentence-Transformers embedding ──► ChromaDB similarity search
                                                              │
                         data/portfolio.json ──(indexed)──────┘
                                                              ▼
                            Top-N relevant projects + job description
                                                              ▼
                              LangChain prompt ──► Groq LLM (Llama 3) ──► Cold email
```

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI |
| `portfolio_loader.py` | Loads `data/portfolio.json` and turns projects into text for embedding |
| `chroma_db.py` | Persistent ChromaDB collection (`all-MiniLM-L6-v2` embeddings, cosine similarity) |
| `email_generator.py` | Builds the prompt and calls the Groq LLM via `langchain-groq` |

## 🚀 Setup

```bash
git clone https://github.com/ShehryarRaza09/cold-email-generator.git
cd cold-email-generator

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`) with your Groq API key:

```
GROQ_API_KEY=your_groq_api_key_here
```

You can also paste the key into the sidebar at runtime instead.

## ▶️ Run

```bash
streamlit run app.py
```

The first run downloads the embedding model and indexes `data/portfolio.json` into `chroma_db/`.

## 📝 Using your own portfolio

Edit `data/portfolio.json` (each item has `id`, `project`, `tech_stack`, `description`, `outcome`, `role`),
then click **Reset Portfolio Database** in the sidebar to re-index it.

## ⚙️ Options (sidebar)

- **Model** – the list comes live from Groq for your key (Groq retires models over time); the default is `openai/gpt-oss-120b`
- **Temperature** – higher = more creative
- **Portfolio items to retrieve** – how many matching projects are given to the LLM
