markdown# 🔬 Clinical Trial Adverse Event Intelligence System

> An AI-powered pharmacovigilance system built on real FDA FAERS data.
> Detects drug safety signals, retrieves evidence, and generates regulatory reports
> using LangGraph, RAG, MCP, and NLI-based safety gating.

---

## 🎯 What This Project Does

Pharmacovigilance analysts spend hours manually searching FDA adverse event databases
to detect drug safety signals. This system automates that process using:

- **Signal Detection** — PRR formula to find drug-reaction signals statistically
- **Evidence Retrieval** — RAG pipeline over 50,300 FAERS chunks
- **Safety Gating** — LLM + NLI hallucination prevention
- **CIOMS Reports** — Automated regulatory report generation
- **MCP Server** — 4 clinical tools consumable by any AI agent

---

## 🏗️ Architecture
FDA FAERS Data
↓
Data Ingestion (faers_parser.py)
↓
Section-Aware Chunking (3 strategies)
↓
ChromaDB Vector Store (50,300 chunks)
↓
LangGraph Agent Pipeline
├── LLM Router (decides which sources)
├── Retrieval Node (ChromaDB search)
├── Analytics Node (pandas statistics)
└── Answer Node (Groq LLM)
↓
Safety Gate (LLM + NLI faithfulness)
↓
MCP Server (4 tools)
↓
Streamlit UI

---

## ✨ Key Features

### 1. Hybrid RAG Pipeline
- LLM-based query routing to correct data sources
- Parallel execution of retrieval and analytics nodes
- 3 chunk types: patient reports, drug signals, reaction summaries
- Automatic collection selection based on query intent

### 2. PRR Signal Detection
- Proportional Reporting Ratio formula (FDA/EMA standard)
- Three modes: single pair, drug scan, full database scan
- Signal levels: strong (PRR≥4), moderate (PRR≥2), weak (PRR≥1.5)
- Real signals detected: ASPIRIN hemorrhage PRR=14.19, ACETAMINOPHEN liver failure PRR=8.24

### 3. Two-Layer Hallucination Prevention
- LLM faithfulness check (RAGAS methodology)
- NLI claim verification (cross-encoder/nli-MiniLM2-L6-H768)
- Combined score gates answer before showing to user
- Blocks answers below 0.6 combined threshold

### 4. MCP Server with 4 Clinical Tools
- `detect_signals()` — PRR signal detection
- `get_signal_evidence()` — RAG evidence retrieval
- `generate_summary_report()` — Combined safety report
- `flag_for_review()` — Human review queue management

### 5. CIOMS Report Generation
- CIOMS Form I international standard
- Combines PRR signal + RAG evidence
- Regulatory recommendation included
- 15-day expedited reporting flag for strong signals

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | LangGraph |
| Vector Database | ChromaDB |
| LLM | Groq (llama-3.1-8b-instant) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| NLI Model | cross-encoder/nli-MiniLM2-L6-H768 |
| Signal Detection | PRR (Proportional Reporting Ratio) |
| Evaluation | RAGAS methodology |
| MCP Server | MCP Python SDK |
| UI | Streamlit |
| Experiment Tracking | MLflow (Phase 2) |
| Data Source | FDA FAERS 2023 Q4 |
| Language | Python 3.13 |

---

## 📁 Project Structure
clinical-ae-intelligence/
├── app.py                          # Streamlit UI (4 pages)
├── data/
│   ├── raw/                        # FAERS zip files
│   ├── processed/                  # Merged parquet file
│   ├── chunks/                     # JSON chunk files
│   ├── chromadb/                   # Vector store
│   ├── reports/                    # CIOMS reports
│   └── review_queue.json           # Flagged signals
├── src/
│   ├── ingestion/
│   │   ├── faers_parser.py         # FAERS download + parsing
│   │   ├── chunker.py              # 3 chunking strategies
│   │   └── embedder.py             # ChromaDB embedding
│   ├── rag/
│   │   ├── state.py                # LangGraph TypedDict state
│   │   ├── nodes.py                # 5 graph nodes
│   │   └── graph.py                # LangGraph pipeline
│   ├── signal_detection/
│   │   └── prr.py                  # PRR formula
│   ├── evaluation/
│   │   ├── ragas_eval.py           # LLM faithfulness gate
│   │   └── nli_check.py            # NLI claim verification
│   ├── reporting/
│   │   └── cioms.py                # CIOMS report generation
│   └── mcp_server/
│       └── server.py               # MCP server with 4 tools
└── requirements.txt

---

## 🚀 Quick Start

### Prerequisites
- Python 3.13
- 8GB+ RAM
- 10GB+ free disk space
- Groq API key (free at console.groq.com)

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/clinical-ae-intelligence.git
cd clinical-ae-intelligence

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Add your GROQ_API_KEY to .env
```

### Data Setup (One Time)

```bash
# Step 1: Download and parse FAERS data
python src/ingestion/faers_parser.py

# Step 2: Create chunks and embed into ChromaDB
python src/ingestion/embedder.py
# Note: Takes 30-60 minutes on first run
```

### Run the Application

```bash
# Start Streamlit UI
streamlit run app.py
```

Open browser at `http://localhost:8501`

---

## 💡 Example Queries

### Signal Detection
Drug: ACETAMINOPHEN
→ PRR 8.24 for Acute hepatic failure (STRONG signal)
→ PRR 6.12 for Intentional overdose (STRONG signal)
Drug: ASPIRIN
→ PRR 268.5 for Drug-drug interaction error (STRONG signal)
→ PRR 65.97 for Intracranial hemorrhage (STRONG signal)

### Evidence Search
"What are the safety signals for warfarin?"
→ Route: drug_signals + patient_reports
→ Faithfulness: 0.85
→ Answer with citations from FAERS
"Which drugs cause nausea?"
→ Route: reaction_summaries
→ Top drugs: MOUNJARO (1146), OZEMPIC (634)

### Analytics
"Which country has most adverse event reports?"
→ Route: analytics (pandas)
→ US: 1,558,570 reports

---

## 🔬 Signal Detection Results

Real signals detected from FDA FAERS 2023 Q4:

| Drug | Reaction | PRR | Signal Level |
|------|----------|-----|-------------|
| ASPIRIN | Intracranial hemorrhage | 65.97 | Strong |
| ASPIRIN | Premature delivery | 57.46 | Strong |
| ASPIRIN | Drug-drug interaction | 268.5 | Strong |
| ACETAMINOPHEN | Acute hepatic failure | 8.24 | Strong |
| WARFARIN | Hemorrhage | 6.12 | Strong |

---

## 🛡️ Safety Architecture
LLM Answer
↓
Layer 1: LLM Faithfulness Check
"Is every claim grounded in context?"
↓
Layer 2: NLI Claim Verification
"Does context support each sentence?"
↓
Combined Score >= 0.6
↓
Show to user / Block with warning

---

## 🤝 MCP Integration

Connect to Claude Desktop by adding to config:

```json
{
  "mcpServers": {
    "clinical-ae-intelligence": {
      "command": "python",
      "args": ["path/to/src/mcp_server/server.py"],
      "env": {
        "GROQ_API_KEY": "your_key_here"
      }
    }
  }
}
```

Available tools:
- `detect_signals` — Find PRR signals for any drug
- `get_signal_evidence` — RAG evidence with safety gate
- `generate_summary_report` — Full clinical safety report
- `flag_for_review` — Add to pharmacovigilance review queue

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| FAERS Records | 2,832,185 |
| Chunks Indexed | 50,300 |
| Unique Drugs | 5,637 |
| Unique Reactions | 14,336 |
| Embedding Model | all-MiniLM-L6-v2 |
| Faithfulness Threshold | 0.70 |
| NLI Threshold | 0.50 |
| Combined Gate | 0.60 |

---

## 🗺️ Roadmap

- [x] FAERS data ingestion
- [x] Section-aware chunking
- [x] ChromaDB vector store
- [x] LangGraph RAG pipeline
- [x] PRR signal detection
- [x] LLM faithfulness gate
- [x] NLI hallucination check
- [x] MCP server with 4 tools
- [x] CIOMS report generation
- [x] Streamlit UI
- [ ] MLflow experiment tracking
- [ ] ROR signal detection
- [ ] Multiple FAERS quarters
- [ ] PDF report export

---

## 👤 Author

Built by Jawakar
Scientific Informatics Engineer at Zifo
Targeting AI/ML Engineer roles at pharma AI companies

---

## 📄 License

MIT License — free to use and modify

---

## ⚠️ Disclaimer

This system is for research and portfolio demonstration purposes only.
Not intended for clinical use or actual regulatory submissions.
Always consult qualified pharmacovigilance professionals.