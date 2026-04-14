# AI Research Assistant

A production-ready AI Research Assistant utilizing **Retrieval-Augmented Generation (RAG)** and a **Multi-Agent System** architecture. This application allows users to upload documents (PDFs, text files), semantically searches them, and uses an intelligent routing controller to retrieve information either from local documents or the broader internet to synthesize accurate, context-aware answers.

![UI Placeholder](https://via.placeholder.com/800x400?text=Streamlit+UI+Placeholder)

## Architecture Explanation

This project is built using:
- **LangChain & LangGraph:** Core framework for the multi-agent system and RAG pipelines.
- **HuggingFace Embeddings & FAISS:** Lightweight, fast, and local vector database for retrieving document chunks. `all-MiniLM-L6-v2` is used for embeddings.
- **OpenAI (gpt-4o-mini):** Drives the agent controller's decision-making and final summarization.
- **DuckDuckGo:** Provides the external web search capabilities.
- **Streamlit:** Powers the responsive, stateful User Interface.

### The Multi-Agent Workflow
1. **Planner Agent (Controller):** Analyzes the user query and decides if the query requires Internal Document Search (RAG), Web Search, or both.
2. **Research Agent:** Interfaces with the Vector Store (FAISS) using Semantic Search to find exact context from uploaded documents.
3. **Web Search Agent:** Re-formats the query and queries the internet for up-to-date or broad external context.
4. **Summarization Agent:** Consolidates contexts gathered from the routing path, computes a confidence score, logs the original sources, and generates the Final Answer.
5. **Evaluator (Bonus):** Runs in the background to provide a self-assessment on the relevance of the answer.

## Setup Instructions

1. **Clone or Download the Repository**

2. **Set up a Virtual Environment (Optional but recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**
   Initialize the `.env` file from the example template:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your **OpenAI API Key**:
   ```
   OPENAI_API_KEY=sk-...
   ```

5. **Run the Application**
   ```bash
   streamlit run app.py
   ```
   
6. **Usage**
   - Upload a PDF or Text file via the sidebar.
   - Wait for "Processing Complete!" message.
   - Use the chat input to ask questions about your document or the web. Focus specifically on your document, and the assistant will automatically route the query to the Research Agent and supply a confidence score!

## Code Layout
- `app.py`: Main Streamlit app
- `/agents`: Contains LangGraph State, Controller, Sub-Agents, and Tools.
- `/rag`: Ingestion mechanism (PyPDFLoader) and FAISS Vector Database management.
- `/ui`: Presentational wrappers for Streamlit.
- `/utils`: Logging, Configuration, and background Evaluator metrics.
