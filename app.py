import streamlit as st
import os
from langchain_community.document_loaders import UnstructuredHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Set Streamlit page configuration with a premium icon and layout
st.set_page_config(
    page_title="Samsung Washing Machine Manual RAG Chatbot",
    page_icon="🧼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for high-quality, premium visual appearance
st.markdown("""
    <style>
    /* Styling main page title with modern gradients */
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1428a0, #2b6cb0, #00d2ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    /* Subtitle styling */
    .subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        color: #555555;
        margin-bottom: 2rem;
    }
    
    /* Footer styles */
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #f8f9fa;
        color: #6c757d;
        text-align: center;
        padding: 10px 0;
        font-size: 0.85rem;
        border-top: 1px solid #e9ecef;
        z-index: 999;
    }
    
    /* Styled container for sidebar description */
    .sidebar-desc {
        background-color: #f0f4f8;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #1428a0;
        margin-bottom: 1.5rem;
        font-size: 0.9rem;
    }

    /* Custom form styling for responsive layout */
    .stForm {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    </style>
""", unsafe_allow_html=True)

# Define local relative path to manual
MANUAL_FILE_PATH = "washing_machine_manual.html"

# ==========================================
# 1. Document Loading
# ==========================================
@st.cache_data(show_spinner=False)
def load_documents(file_path: str):
    """
    Loads document from the specified local HTML file path.
    Cached using @st.cache_data to prevent re-reading the file on every interaction.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Manual file '{file_path}' not found in the project root directory.")
    
    # Utilizing UnstructuredHTMLLoader to load the plain text content of the HTML manual
    loader = UnstructuredHTMLLoader(file_path=file_path)
    return loader.load()

# ==========================================
# 2. Vectorstore Creation
# ==========================================
@st.cache_resource(show_spinner=False)
def create_vectorstore(_documents, openai_api_key: str):
    """
    Splits loaded documents and initializes an in-memory Chroma vectorstore.
    Cached using @st.cache_resource to prevent re-indexing the manual on every interaction.
    """
    # Initialize character splitter with appropriate chunk size and overlap
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(_documents)
    
    # Initialize OpenAIEmbeddings using the user provided API key
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=openai_api_key)
    
    # Load document splits into Chroma vectorstore (runs in-memory)
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    return vectorstore

# ==========================================
# 3. RAG Chain Configuration
# ==========================================
def create_rag_chain(retriever, openai_api_key: str):
    """
    Sets up the LLM, ChatPromptTemplate, and builds the RAG chain using LCEL.
    """
    # Initialize chat model with temperature = 0 for deterministic and focused answers
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
    
    # Define system instructions and context-aware prompt structure
    prompt = ChatPromptTemplate.from_template("""You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.

Question: {question} 
Context: {context} 
Answer:""")
    
    # Chain components: context retriever and question passthrough to prompt to LLM
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )
    return rag_chain

# ==========================================
# 4. Query Invocation
# ==========================================
def get_response(chain, question: str) -> str:
    """
    Invokes the built RAG chain with the user question and returns the text response.
    """
    response = chain.invoke(question)
    return response.content

# ==========================================
# 5. Main Execution
# ==========================================
def main():
    # Sidebar Section
    st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/2/24/Samsung_Logo.svg", width=150)
    st.sidebar.markdown("### About the Project")
    st.sidebar.markdown(
        """
        <div class='sidebar-desc'>
        This context-aware RAG Chatbot integrates the Samsung Washing Machine manual to provide immediate 
        operational guidance, warning message explanation, and mode instructions.
        </div>
        """, 
        unsafe_allow_html=True
    )
    
    st.sidebar.markdown("### Instructions")
    st.sidebar.markdown(
        """
        1. **Provide OpenAI API Key** below.
        2. **Enter your question** about wash modes or warning codes.
        3. Click **Ask** to retrieve context-aware answers.
        """
    )
    
    # Secure API Key retrieval (checks Streamlit secrets first, then sidebar text input)
    secrets_api_key = st.secrets.get("OPENAI_API_KEY", "")
    
    if secrets_api_key:
        st.sidebar.success("🔒 API Key loaded from Streamlit Secrets.")
        api_key = secrets_api_key
    else:
        api_key = st.sidebar.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-proj-...",
            help="Your key is processed locally and never stored on our servers."
        )
    
    # Main Dashboard UI
    st.markdown("<div class='main-title'>Samsung Washing Machine Manual RAG Chatbot</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Ask questions about manual codes, cleaning cycles, daily washes, and warning signs.</div>", unsafe_allow_html=True)
    
    # Initialize chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    # Render chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
    # Form for user input to handle submission and Clear button flow
    with st.form(key="qa_form", clear_on_submit=True):
        user_question = st.text_input("Enter your question:", placeholder="e.g., What is the cycle for DRUM CLEAN?")
        submit_button = st.form_submit_button("Ask")

    # Layout for Clear button
    col_clear, _ = st.columns([1, 4])
    with col_clear:
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Process submission
    if submit_button and user_question:
        # Check if the API key is provided
        if not api_key:
            st.error("🔑 Please enter a valid OpenAI API Key in the sidebar or configure it in your application settings.")
            return
            
        # Display user message in chat
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)
            
        # Spinner while loading resources, embeddings, and fetching answers
        with st.spinner("Analyzing manual and generating response..."):
            try:
                # 1. Load documents locally
                documents = load_documents(MANUAL_FILE_PATH)
                
                # 2. Setup vectorstore & embeddings
                vectorstore = create_vectorstore(documents, api_key)
                retriever = vectorstore.as_retriever()
                
                # 3. Create RAG chain
                chain = create_rag_chain(retriever, api_key)
                
                # 4. Generate answer
                answer = get_response(chain, user_question)
                
                # Show assistant response
                st.session_state.messages.append({"role": "assistant", "content": answer})
                with st.chat_message("assistant"):
                    st.markdown(answer)
                    
            except FileNotFoundError as fnf_error:
                st.error(f"📂 Missing manual asset: {fnf_error}")
            except Exception as e:
                # Provide user-friendly alert for any configuration, network, or API errors
                st.error(f"❌ An error occurred: {e}")
                
    # Premium styled footer
    st.markdown(
        """
        <div class='footer'>
            Powered by LangChain • ChromaDB • OpenAI • Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
