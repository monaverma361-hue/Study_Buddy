# 📚 Study Buddy – Multi-Agent AI Learning Assistant

Study Buddy is an AI-powered learning assistant built using LangGraph, LangChain, Google Gemini, and PostgreSQL. It uses a multi-agent architecture to provide personalized learning support through specialized AI agents.

It also features a long-term memory system that remembers student preferences, learning goals, knowledge levels, and personal context across conversations.

## 🚀 Key Features

### 1. Multi-Agent Architecture

A Supervisor Agent routes user queries to specialized agents:

- Tutor: Academic explanations and doubt resolution.
- Assessment: Quizzes, MCQs, assignments, and answer evaluation.
- Planner: Personalized study plans and schedules.
- Revision: Revision notes, summaries, and practice questions.
- Web Search: External information retrieval using Tavily.
- End Node: Greetings and general conversations.

### 2. Long-Term Memory

- Extracts important student information from conversations.
- Uses Jina embeddings and PostgreSQL pgvector for semantic retrieval.
- Uses a Memory Relevance Agent to identify useful memories.
- Personalizes responses using retrieved memories.

### 3. Semantic Memory Deduplication

- Detects duplicate memories even when expressed differently.
- Uses semantic search and LLM-based comparison.
- Supports four decisions: DUPLICATE, UPDATE, NEW, and UNCERTAIN.

### 4. Persistent Conversation Management

- PostgreSQL-based LangGraph checkpointing.
- Multiple independent conversation threads.
- Persistent conversation history and thread metadata.

### 5. Observability

LangSmith integration for tracing and debugging agent workflows.

---

## 🏗️ System Architecture

```
             USER QUERY
                 |
                 v
         MEMORY RETRIEVAL
                 |
                 v
        MEMORY RELEVANCE AGENT
                 |
                 v
             SUPERVISOR
                 |
       +---------+---------+
       |         |         |
       v         v         v
     TUTOR   ASSESSMENT  PLANNER
       |         |         |
       +---------+---------+
                 |
          REVISION / WEB
                 |
                 v
          RESPONSE GENERATION
                 |
                 v
            MEMORY SAVING
                 |
                 v
                END
```

## 🛠️ Technology Stack

| Category | Technology |
| --- | --- |
| Programming Language | Python |
| AI Model | Google Gemini |
| Agent Framework | LangChain |
| Workflow Orchestration | LangGraph |
| Database | PostgreSQL |
| Vector Search | pgvector |
| Embeddings | Jina AI |
| Frontend | Streamlit |
| Web Search | Tavily |
| Checkpointing | LangGraph PostgreSQL Checkpointer |
| Observability | LangSmith |

## 📂 Project Structure

- study-buddy/
  - backend/
    - database.py
    - long_term_memory.py
    - langgraph_backend_postgress.py
  - frontend/
    - streamlit_frontend_postgres.py
  - docker-compose.yml
  - requirements.txt
  - .env
  - .gitignore
  - README.md

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/monaverma361-hue/Study_Buddy
cd study-buddy
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a .env file:

```env
GOOGLE_API_KEY=your_google_api_key
JINA_API_KEY=your_jina_api_key
TAVILY_API_KEY=your_tavily_api_key
DATABASE_URL=your_postgresql_connection_string
LANGSMITH_API_KEY=your_langsmith_api_key
```

### 5. Start PostgreSQL

```bash
docker compose up -d
```

Ensure PostgreSQL and pgvector are configured.

### 6. Run the Application

Start the backend, then launch Streamlit:

```bash
streamlit run frontend/streamlit_frontend_postgres.py
```

## 👩‍💻 Project Overview

Study Buddy demonstrates how multi-agent systems, semantic memory, and persistent conversational state can work together to create an intelligent learning companion that understands student needs and personalizes learning experiences over time.
