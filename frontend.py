import streamlit as st
import os
import tempfile
import time

# Import backend components
from backend import (
    setup_logger,
    DocProcessor,
    get_vector_manager,
    research_assistant_app,
    evaluate_response
)

logger = setup_logger(__name__)

# Basic Page Config
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🤖",
    layout="wide"
)

# Initialize Session State Variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_processor" not in st.session_state:
    st.session_state.doc_processor = DocProcessor()

# Re-init vector manager singletons to ensure they exist on page load
vm = get_vector_manager()

def render_sidebar():
    """Renders the standard sidebar components."""
    with st.sidebar:
        st.title("📚 AI Research Assistant")
        st.markdown(
            "An enterprise-ready intelligence tool powered by **Retrieval-Augmented Generation (RAG)** "
            "and **Multi-Agent Systems**."
        )
        st.divider()
        st.header("Upload Document")
        uploaded_file = st.file_uploader(
            "Upload a research paper or document", 
            type=['pdf', 'txt', 'md'], 
            help="Supported formats: PDF, TXT, MD"
        )
        
        st.divider()
        st.info(
            "**Architecture:**\n\n"
            "- Controller Agent\n"
            "- Research Agent (RAG)\n"
            "- Web Search Agent\n"
            "- Summarization Agent"
        )
        
        return uploaded_file

def display_message(role: str, content: str, sources: list = None, confidence: float = None):
    """Renders a chat message with structured metadata."""
    with st.chat_message(role):
        st.markdown(content)
        
        if role == "assistant":
            if sources or confidence is not None:
                with st.expander("🔍 View Metadata & Sources", expanded=False):
                    if confidence is not None:
                        # Assuming confidence 0.0-1.0
                        color = "green" if confidence >= 0.7 else "orange" if confidence >= 0.4 else "red"
                        # Handle case where FAISS wasn't used but confidence is 0.5 (fallback)
                        st.markdown(f"**Confidence Score:** :{color}[**{confidence:.2f}** / 1.0]")
                    
                    if sources:
                        st.markdown("**Sources Used:**")
                        unique_sources = set(sources)
                        for src in unique_sources:
                            st.markdown(f"- `{src}`")
                        
                        if not unique_sources or all(s == 'Unknown' for s in unique_sources):
                            pass

def main():
    uploaded_file = render_sidebar()

    # Handle file upload
    if uploaded_file is not None:
        file_details = {"FileName": uploaded_file.name, "FileType": uploaded_file.type}
        
        # Check if already processed
        if "processed_file" not in st.session_state or st.session_state.processed_file != uploaded_file.name:
            with st.sidebar.status("Processing Document...", expanded=True) as status:
                try:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name
                    
                    st.write("Chunking document...")
                    chunks = st.session_state.doc_processor.load_document(tmp_path)
                    
                    # Fix metadata source to actual name
                    for chunk in chunks:
                        chunk.metadata["source"] = uploaded_file.name
                        
                    st.write(f"Generating embeddings for {len(chunks)} chunks...")
                    vm.add_documents(chunks)
                    
                    # Cleanup
                    os.unlink(tmp_path)
                    
                    st.session_state.processed_file = uploaded_file.name
                    status.update(label="Process Complete!", state="complete", expanded=False)
                    st.sidebar.success(f"Successfully processed {uploaded_file.name}")
                except Exception as e:
                    logger.error(f"Error processing file: {str(e)}")
                    status.update(label="Error Processing File", state="error", expanded=False)
                    st.sidebar.error(str(e))

    # Main UI area
    st.title("Agents Interface")
    
    # Display chat history
    for msg in st.session_state.messages:
        display_message(
            role=msg["role"], 
            content=msg["content"], 
            sources=msg.get("sources"), 
            confidence=msg.get("confidence")
        )

    # Chat Input
    if prompt := st.chat_input("Ask a question about your documents or the web..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt, "sources": None, "confidence": None})
        display_message("user", prompt)

        # Process via Multi-Agent Graph
        with st.spinner("AI Agents are thinking..."):
            
            # Initial state setup
            init_state = {
                "query": prompt,
                "chat_history": st.session_state.messages,
                "plan": "",
                "extracted_information": [],
                "sources": [],
                "distances": [],
                "final_answer": "",
                "confidence_score": 0.0
            }
            
            start_time = time.time()
            
            try:
                # Run the LangGraph application
                final_state = research_assistant_app.invoke(init_state)
                
                # Extract outputs
                answer = final_state.get("final_answer", "Sorry, I could not generate an answer.")
                sources = final_state.get("sources", [])
                confidence = final_state.get("confidence_score")
                
                # Optional Evaluation Logging for Bonus
                eval_str = evaluate_response(prompt, answer)
                logger.info(f"Interaction Evaluation: {eval_str}")
                
            except Exception as e:
                logger.error(f"Pipeline error: {str(e)}")
                answer = f"An error occurred during agent execution: {str(e)}\n\n(Did you set your HUGGINGFACEHUB_API_TOKEN in the `.env` file?)"
                sources = []
                confidence = 0.0

            time_taken = time.time() - start_time
            logger.info(f"Query processed in {time_taken:.2f} seconds.")

        # Update and Display
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "confidence": confidence
        })
        display_message("assistant", answer, sources, confidence)

if __name__ == "__main__":
    main()
