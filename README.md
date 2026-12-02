# AI Law Agent

An intelligent legal assistant for asking questions about the Constitution of the Islamic Republic of Pakistan (1973, as amended). The application combines LangChain agents, Groq-hosted language models, ChromaDB vector search, and a Streamlit interface.

## Overview

AI Law Agent retrieves relevant constitutional provisions, analyzes legal document text, searches current legal information, and performs safe arithmetic for legal or financial calculations.

The project includes:

- Semantic retrieval over the Constitution of Pakistan
- Structured extraction from uploaded text documents
- Live web search for recent judgments and legal developments
- Safe calculation of fines, interest, rent, and compensation
- Multi-turn chat with tool-call transparency
- A sample rental agreement for demonstration

## Features

### Constitutional search

The Constitution PDF is divided into overlapping text chunks, embedded with `all-MiniLM-L6-v2`, and stored in ChromaDB. A cosine-similarity search retrieves the most relevant provisions for each query. Retrieved content includes article references and source page numbers when available.

### Legal document analysis

The document analyzer detects common agreement types and extracts:

- Document type
- Dates
- Monetary values
- Article, section, clause, schedule, and annexure references
- Termination, payment, penalty, jurisdiction, governing-law, and notice clauses
- Word and character counts

### Web search

Tavily provides live search results for recent judgments, constitutional amendments, and legal developments. Web search is optional and is disabled with a clear fallback message when `TAVILY_API_KEY` is not configured.

### Safe calculator

The calculator evaluates arithmetic expressions using Python's abstract syntax tree module instead of executing raw expressions with `eval`. It supports addition, subtraction, multiplication, division, floor division, modulus, exponentiation, and parentheses.

## Technology Stack

| Component | Technology |
| --- | --- |
| User interface | Streamlit |
| Agent framework | LangChain and LangGraph |
| Language model | Groq `openai/gpt-oss-20b` |
| Vector database | ChromaDB |
| Embeddings | Sentence Transformers `all-MiniLM-L6-v2` |
| PDF processing | PyPDF |
| Web search | LangChain Tavily integration |
| Configuration | python-dotenv |

## Project Structure

```text
legal_assistant_agent/
├── agent/
│   ├── __init__.py
│   ├── law_agent.py
│   └── tools.py
├── data/
│   ├── constitution.pdf
│   └── sample_contract.txt
├── app.py
├── indexer.py
├── requirements.txt
├── .env.example
├── .gitignore
├── writeup.txt
├── LICENSE
├── stuff/
│   ├── screenshot.png
│   └── screenshot2.png
└── README.md
```

### Key files

- `app.py` — Streamlit interface, chat state, sidebar controls, and tool-call display
- `indexer.py` — PDF extraction, text chunking, embedding generation, and ChromaDB indexing
- `agent/law_agent.py` — Groq language model and LangChain agent configuration
- `agent/tools.py` — Constitution search, document analysis, web search, and calculator tools
- `data/constitution.pdf` — Constitution knowledge base
- `data/sample_contract.txt` — Example rental agreement
- `writeup.txt` — Project write-up
- `stuff/screenshot.png` — Application overview screenshot
- `stuff/screenshot2.png` — Legal-query response screenshot

## Application Preview

### Main interface

The main interface provides API and knowledge-base status, example questions, chat history, and a dedicated panel for tool calls.

![AI Law Agent main interface](stuff/screenshot.png)

### Legal query response

The application presents a conversational answer alongside the tools used and their outputs.

![AI Law Agent legal query response](stuff/screenshot2.png)

## Requirements

- Python 3.10 or newer
- Groq API key
- Optional Tavily API key
- Internet access during initial package installation, embedding-model download, and live web searches

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/armankhan8150/legal_assistant_agent.git
cd legal_assistant_agent
```

### 2. Create and activate a virtual environment

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Copy `.env.example` to `.env`:

Windows:

```powershell
Copy-Item .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

Set the required environment variables:

```dotenv
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

`GROQ_API_KEY` is required. `TAVILY_API_KEY` is optional.

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit. In the sidebar, select **Index Constitution** to create the local ChromaDB index.

The index is persistent and normally needs to be created only once. Use **Re-index Constitution** when the PDF or indexing logic changes.

## Usage

### Constitutional questions

- What are the fundamental rights guaranteed by the Constitution of Pakistan?
- What does Article 10A provide?
- What is the procedure for removal of the President?
- Explain the freedom of speech provisions.

### Document analysis

Upload a `.txt` legal document or select **Use Sample Rental Agreement**. Then ask the agent to analyze, summarize, or explain the document.

### Legal and financial calculations

- Calculate compound interest on PKR 50,000 at 12 percent over two years.
- Calculate 30 days of rent from a monthly rent of PKR 45,000.
- Calculate the total value of a 12-month agreement.

### Current legal information

If a Tavily API key is configured, ask for recent Supreme Court judgments or constitutional amendments.

## Architecture

```text
User question
      │
      ▼
Streamlit application
      │
      ▼
LangChain tool-calling agent
      │
      ├── Constitution search ── ChromaDB ── Constitution PDF
      ├── Document analyzer ─── Regex-based extraction
      ├── Tavily search ─────── Live web results
      └── Calculator ───────── AST-based arithmetic
      │
      ▼
Final response with tool call history
```

## Indexing Configuration

The default PDF indexing settings are:

| Setting | Value |
| --- | --- |
| Chunk size | 800 characters |
| Chunk overlap | 100 characters |
| Embedding model | `all-MiniLM-L6-v2` |
| Retrieval count | 4 chunks |
| Similarity threshold | 0.25 |
| Vector metric | Cosine similarity |

The index is stored in the `chroma_db/` directory, which is excluded from version control.

## Command-Line Indexing

The Constitution can also be indexed without the Streamlit interface:

```bash
python indexer.py
```

The script reads `data/constitution.pdf` by default and creates or replaces the `pakistan_constitution` collection.

## Security and Privacy

- API keys are loaded from environment variables or a local `.env` file.
- `.env` and `chroma_db/` are excluded through `.gitignore`.
- API keys are not committed to the source code.
- Uploaded document text is processed by the application and sent to the configured language model.
- The calculator rejects unsupported syntax, non-finite values, excessively large powers, and oversized results.

Do not place confidential API keys or sensitive legal documents in public repositories.

## Limitations

AI Law Agent is an informational tool, not a substitute for advice from a qualified legal professional. Retrieved constitutional text may be incomplete or require broader context, and model-generated answers can contain errors. Web search availability depends on the configured Tavily key.

## License

This project is licensed under the terms in [LICENSE](LICENSE). The Constitution text is a public government document; third-party models and libraries remain subject to their respective licenses.
