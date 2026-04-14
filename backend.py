import os
from dotenv import load_dotenv
import logging
import sys
from typing import List, Optional, Tuple, Annotated, TypedDict
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
import json
import operator
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

# ============================================================
# CONFIGURATION
# ============================================================
load_dotenv()

class Config:
    HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
    DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", "HuggingFaceH4/zephyr-7b-beta")
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1500"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
    VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "faiss_index")
    RETRIEVER_K = int(os.getenv("RETRIEVER_K", "4"))

config = Config()

# ============================================================
# LOGGER
# ============================================================
def setup_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

logger = setup_logger(__name__)

# ============================================================
# LLM & EVALUATOR
# ============================================================
def get_llm():
    llm = HuggingFaceEndpoint(
        repo_id=config.DEFAULT_LLM_MODEL,
        huggingfacehub_api_token=config.HUGGINGFACEHUB_API_TOKEN,
        task="text-generation",
        temperature=0.01,
        max_new_tokens=512,
        return_full_text=False
    )
    return ChatHuggingFace(llm=llm)

def evaluate_response(query: str, response: str, context_used: str = "") -> str:
    llm = get_llm()
    prompt = PromptTemplate.from_template(
        "You are an impartial evaluator for an AI system. \n"
        "Evaluate the following AI response for relevance and accuracy based on the user's query.\n\n"
        "User Query: {query}\n"
        "AI Response: {response}\n"
        "Context Available (if any): {context}\n\n"
        "Provide a score out of 10 and a one-sentence justification."
    )
    chain = prompt | llm | StrOutputParser()
    try:
        eval_result = chain.invoke({"query": query, "response": response, "context": context_used})
        return eval_result
    except Exception as e:
        return f"Evaluation failed: {str(e)}"

# ============================================================
# RAG: DOCUMENT LOADER
# ============================================================
class DocProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len
        )

    def load_document(self, file_path: str) -> List[Document]:
        logger.info(f"Loading document from: {file_path}")
        extension = os.path.splitext(file_path)[1].lower()
        try:
            if extension == ".pdf":
                loader = PyPDFLoader(file_path)
            elif extension in [".txt", ".md"]:
                loader = TextLoader(file_path, encoding="utf-8")
            else:
                logger.error(f"Unsupported document format: {extension}")
                raise ValueError(f"Unsupported format: {extension}. Please use PDF or TXT.")

            documents = loader.load()
            logger.info(f"Loaded {len(documents)} split parts/pages. Now chunking...")
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Generated {len(chunks)} chunks.")
            
            for chunk in chunks:
                if 'source' not in chunk.metadata:
                    chunk.metadata['source'] = os.path.basename(file_path)
                    
            return chunks
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            raise e

# ============================================================
# RAG: VECTOR STORE
# ============================================================
class VectorManager:
    def __init__(self):
        self.db_path = config.VECTOR_DB_PATH
        logger.info(f"Initializing VectorManager. Embeddings: {config.EMBEDDING_MODEL_NAME}")
        self.embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
        self.vector_store = None
        self._load_or_init_db()

    def _load_or_init_db(self):
        if os.path.exists(self.db_path):
            try:
                self.vector_store = FAISS.load_local(
                    folder_path=self.db_path, 
                    embeddings=self.embeddings,
                    allow_dangerous_deserialization=True
                )
                logger.info(f"Loaded existing FAISS db from {self.db_path}")
            except Exception as e:
                logger.error(f"Could not load FAISS db: {str(e)}")
        else:
            logger.info("No existing FAISS db found. Will create one upon adding documents.")

    def add_documents(self, documents: List[Document]):
        if not documents:
            logger.warning("No documents to add.")
            return

        if self.vector_store is None:
            logger.info(f"Creating new FAISS db from {len(documents)} documents.")
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            logger.info(f"Adding {len(documents)} documents to existing FAISS db.")
            self.vector_store.add_documents(documents)
            
        self.vector_store.save_local(self.db_path)
        logger.info(f"Saved FAISS db to {self.db_path}")

    def similarity_search_with_score(self, query: str, k: int = config.RETRIEVER_K) -> List[Tuple[Document, float]]:
        if self.vector_store is None:
            logger.warning("Attempted to search but Vector Store is empty.")
            return []
        return self.vector_store.similarity_search_with_score(query, k=k)

    def get_retriever(self, k: int = config.RETRIEVER_K):
        if self.vector_store is None:
            return None
        return self.vector_store.as_retriever(search_kwargs={"k": k})

_vector_manager_instance = None
def get_vector_manager() -> VectorManager:
    global _vector_manager_instance
    if _vector_manager_instance is None:
        _vector_manager_instance = VectorManager()
    return _vector_manager_instance

# ============================================================
# AGENTS: STATE & TOOLS
# ============================================================
class AssistantState(TypedDict):
    query: str
    chat_history: list
    plan: str
    extracted_information: Annotated[list, operator.add]
    sources: Annotated[list, operator.add]
    distances: Annotated[list, operator.add]
    final_answer: str
    confidence_score: float

@tool
def research_document_tool(query: str) -> str:
    """
    Use this tool to search the uploaded documents (PDFs/Text) for information.
    Input should be a specific search query. Returns text chunks and their confidence scores.
    """
    vm = get_vector_manager()
    results = vm.similarity_search_with_score(query)
    if not results:
        return "No information found in the documents."
    formatted_results = []
    for doc, score in results:
        formatted_results.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "distance_score": float(score)
        })
    return json.dumps(formatted_results)

web_search = DuckDuckGoSearchRun()

@tool
def web_search_tool(query: str) -> str:
    """
    Use this tool to search the internet for up-to-date or external information 
    that is not present in the user's uploaded documents.
    """
    return web_search.run(query)

# ============================================================
# AGENTS: SUB-AGENTS
# ============================================================
def research_agent(state: AssistantState):
    query = state["query"]
    raw_results = research_document_tool.invoke({"query": query})
    info = []
    sources = []
    distances = []
    if raw_results and raw_results != "No information found in the documents.":
        try:
            parsed = json.loads(raw_results)
            for item in parsed:
                info.append(item["content"])
                sources.append(item["source"])
                distances.append(item["distance_score"])
        except json.JSONDecodeError:
            info.append(raw_results)
    return {"extracted_information": info, "sources": sources, "distances": distances}

def web_search_agent(state: AssistantState):
    query = state["query"]
    llm = get_llm()
    prompt = PromptTemplate.from_template("Generate a concise google search query for: {query}")
    search_query = (prompt | llm | StrOutputParser()).invoke({"query": query})
    raw_results = web_search_tool.invoke({"query": search_query})
    return {"extracted_information": [f"Web Search Result:\n{raw_results}"], "sources": ["Web Search"], "distances": []}

def summarization_agent(state: AssistantState):
    llm = get_llm()
    info_text = "\n\n---\n\n".join(state["extracted_information"]) if state.get("extracted_information") else "No additional information retrieved."
    prompt = PromptTemplate.from_template(
        "You are an AI Research Assistant. Answer the user's query comprehensively using ONLY the following extracted information contexts.\n\n"
        "Contexts:\n{info}\n\n"
        "User Query: {query}\n\n"
        "If the contexts do not contain enough information to answer the query fully, state that clearly.\n"
        "Final Answer:"
    )
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"query": state["query"], "info": info_text})
    
    distances = state.get("distances", [])
    confidence = 0.0
    if distances:
        avg_dist = sum(distances) / len(distances)
        confidence = max(0.0, min(1.0, 1.0 - (avg_dist / 2.0)))
    else:
        confidence = 0.5
    return {"final_answer": response, "confidence_score": confidence}

# ============================================================
# AGENTS: CONTROLLER GRAPH
# ============================================================
class RoutingDecision(BaseModel):
    plan: str = Field(description="The step-by-step plan to answer the query")
    use_research: bool = Field(description="True if internal document context is needed to answer the query")
    use_web: bool = Field(description="True if external web search is needed to answer the query")

def planner_node(state: AssistantState):
    logger.info(f"Planner analyzing query: {state['query']}")
    llm = get_llm()
    parser = PydanticOutputParser(pydantic_object=RoutingDecision)
    try:
        prompt = PromptTemplate(
            template="You are the master controller for an AI Research Assistant. "
                     "User Query: {query}\n"
                     "You have access to 1) Internal Document Search (uploaded PDFs/text) and 2) Web Search. "
                     "If the query asks about 'the document', 'the uploaded file', or seems highly context-specific, use_research must be True. "
                     "If the query asks about current events, general knowledge not provided, or explicit web searches, use_web must be True. "
                     "You can set both to True if necessary. If neither seems explicitly necessary, default to use_research.\n\n"
                     "{format_instructions}\n"
                     "Provide ONLY the JSON output.",
            input_variables=["query"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        chain = prompt | llm | parser
        decision = chain.invoke({"query": state["query"]})
        logger.info(f"Planner Decision - Research: {decision.use_research}, Web: {decision.use_web}, Plan: {decision.plan}")
        return {
            "plan": decision.plan, 
            "use_research": decision.use_research,
            "use_web": decision.use_web
        }
    except Exception as e:
        logger.error(f"Planner failed: {e}. Defaulting to research only.")
        return {"plan": "Default fallback plan", "use_research": True, "use_web": False}

def setup_graph():
    class ExtState(AssistantState):
        use_research: bool
        use_web: bool
        
    workflow = StateGraph(ExtState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("research", research_agent)
    workflow.add_node("web_search", web_search_agent)
    workflow.add_node("summarize", summarization_agent)

    workflow.set_entry_point("planner")
    
    def route_after_plan(state: ExtState):
        if state.get("use_research"):
            return "research"
        elif state.get("use_web"):
            return "web_search"
        return "summarize"
        
    def route_after_research(state: ExtState):
        if state.get("use_web"):
            return "web_search"
        return "summarize"
        
    workflow.add_conditional_edges("planner", route_after_plan, {"research": "research", "web_search": "web_search", "summarize": "summarize"})
    workflow.add_conditional_edges("research", route_after_research, {"web_search": "web_search", "summarize": "summarize"})
    workflow.add_edge("web_search", "summarize")
    workflow.add_edge("summarize", END)
    return workflow.compile()

research_assistant_app = setup_graph()
