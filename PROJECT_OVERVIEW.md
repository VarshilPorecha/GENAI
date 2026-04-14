# AI Research Assistant - Project Overview

This project is an enterprise-ready **AI Research Assistant** built with Python, Streamlit, LangChain, and LangGraph. It leverages **Retrieval-Augmented Generation (RAG)** and a **Multi-Agent System** to intelligently answer user queries by either searching through user-uploaded documents or fetching current information from the web.

## Core Architecture and Workflows

The application operates as a directed graph (powered by LangGraph) that routes user queries through specialized AI agents. This graph architecture ensures that each query is handled by the most appropriate tool before being synthesized into a final answer.

### The Agentic Workflow
1. **Controller / Planner Agent:** Receives the user's query and decides the execution plan. It determines if the query requires reading the internal uploaded documents (`use_research=True`), searching the internet (`use_web=True`), or both.
2. **Research Agent:** If routed here, this agent queries the internal Vector Database (FAISS) using the user's query to find relevant chunks of text from uploaded documents.
3. **Web Search Agent:** If routed here, this agent uses an LLM to generate an optimized search query and uses DuckDuckGo to find external, up-to-date information.
4. **Summarization Agent:** Takes all the extracted information from the Research and Web Search agents and synthesizes a comprehensive final answer. It also calculates a confidence score based on the relevance (distance scores) of the retrieved documents.

---

## Detailed Functionality Breakdown

### 1. Configuration & Setup (`Config` & Logger)
- **Environment Management:** Loads API keys (like HuggingFace tokens) and model preferences from a `.env` file.
- **Model Defaults:** Uses `Qwen/Qwen2.5-72B-Instruct` for reasoning and `all-MiniLM-L6-v2` for embeddings by default (configurable).
- **RAG Settings:** Manages chunk sizes, overlaps, vector DB paths, and the number of returned chunks (k) for retrieval.
- **Dedicated Logger:** A standardized logging system to track application states, warnings, and errors in the console.

### 2. Document Processing (`DocProcessor`)
- **File Upload Support:** Handles `.pdf`, `.txt`, and `.md` file formats.
- **Document Loading:** Dynamically uses `PyPDFLoader` for PDFs and `TextLoader` for text files.
- **Text Chunking:** Utilizes a `RecursiveCharacterTextSplitter` to break down large documents into manageable, overlapping chunks based on configuration settings.
- **Metadata Management:** Injects source file names into chunks to track where information originated.

### 3. Vector Database Management (`VectorManager`)
- **Embeddings:** Generates vector embeddings for document chunks using lightweight HuggingFace models.
- **FAISS Storage:** Manages a local FAISS (Facebook AI Similarity Search) index to store and quickly retrieve document vectors.
- **Similarity Search:** Performs L2 distance-based similarity searches to find the most relevant document chunks based on a user's query. Provides distance scores for confidence calculation.

### 4. Specialized Tools
- **`research_document_tool`:** An interface for agents to perform similarity searches on the FAISS vector database. Returning textual content and distance scores.
- **`web_search_tool`:** A wrapper around `DuckDuckGoSearchRun` allowing agents to perform internet searches.

### 5. AI Evaluation (`evaluate_response`)
- **Self-Evaluation:** An independent LLM chain acting as an impartial judge that evaluates its own final responses based on relevance to the query, providing a score out of 10 and a justification. This metric is logged for observability.

### 6. User Interface (Streamlit)
- **Sidebar Elements:** Upload functionality for research documents and system architecture information.
- **Document Status:** Real-time feedback and spinners showing chunking and embedding progress when a user uploads a new document.
- **Interactive Chat Interface:** Maintains chat history (`st.session_state.messages`) and provides a chat input widget for user queries.
- **Metadata Transparency:** Extensible chat bubbles that show "Metadata & Sources", displaying the confidence score (color-coded as green, orange, or red) and the exact filenames or web sources used to formulate the assistant's answer.
