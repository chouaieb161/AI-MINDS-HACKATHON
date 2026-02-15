import os
import streamlit as st
from typing import Dict, List, Optional, Any
from dotenv import load_dotenv

# LangChain imports
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.tools import Tool
from langchain_classic.agents import ZeroShotAgent, AgentExecutor
from langchain_classic.chains import LLMChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.documents import Document
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.outputs import LLMResult

# Import tool functions
from tools.audio_tool import process_audio
from tools.fd_tool import process_file
from tools.image_tool import process_image
from tools.web_search_tool import web_search
from tools.database_tool import DatabaseQueryTool, query_database

# For data visualization
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
from langchain_community.utilities import SQLDatabase

# Load environment variables
load_dotenv()


class StreamlitCallbackHandler(BaseCallbackHandler):
    """
    Callback handler for streaming LLM responses to Streamlit
    """
    def __init__(self, container):
        self.container = container
        self.text = ""
        self.placeholder = container.empty()
    
    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any) -> None:
        """Called when LLM starts"""
        self.text = ""
        self.placeholder.markdown("🤔 Thinking...")
    
    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        """Called when a new token is generated"""
        self.text += token
        self.placeholder.markdown(self.text + "▌")
    
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Called when LLM ends"""
        self.placeholder.markdown(self.text)
    
    def on_llm_error(self, error: Exception, **kwargs: Any) -> None:
        """Called when LLM encounters an error"""
        self.placeholder.error(f"Error: {str(error)}")
    
    def on_tool_start(self, serialized: Dict[str, Any], input_str: str, **kwargs: Any) -> None:
        """Called when a tool starts"""
        tool_name = serialized.get("name", "Unknown Tool")
        self.placeholder.info(f"🔧 Using tool: **{tool_name}**\nInput: {input_str[:100]}...")
    
    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        """Called when a tool ends"""
        self.placeholder.success(f"✅ Tool completed")
    
    def on_agent_action(self, action, **kwargs: Any) -> None:
        """Called when agent takes an action"""
        self.placeholder.info(f"🎯 Action: {action.tool}\nInput: {action.tool_input[:100]}...")
    
    def on_agent_finish(self, finish, **kwargs: Any) -> None:
        """Called when agent finishes"""
        pass


# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'agent_executor' not in st.session_state:
    st.session_state.agent_executor = None
if 'long_term_memory' not in st.session_state:
    st.session_state.long_term_memory = None
if 'db_config' not in st.session_state:
    st.session_state.db_config = None
if 'db_schema' not in st.session_state:
    st.session_state.db_schema = None


def query_database_with_nl(natural_query: str, db_config: Dict, llm: ChatOllama) -> Dict:
    """
    Process natural language query, convert to SQL, execute, and return results
    """
    try:
        # Create database URI
        db_uri = f"mysql+mysqlconnector://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config.get('port', 3306)}/{db_config['database']}"
        
        # Create database query tool
        db_tool = DatabaseQueryTool(db_uri, llm)
        
        # Execute query from natural language
        result = db_tool.query_from_natural_language(natural_query)
        
        if result.get("success"):
            # Parse the result string into structured data
            result_text = result.get('result', '')
            sql_query = result.get('sql_query', '')
            
            # Try to parse result as rows
            try:
                # Result comes as string representation, try to parse it
                if result_text and result_text != "[]":
                    # LangChain returns results as list of tuples
                    # We need to convert to proper format
                    return {
                        "success": True,
                        "sql_query": sql_query,
                        "result_text": result_text,
                        "data": result_text  # Raw result
                    }
                else:
                    return {
                        "success": True,
                        "sql_query": sql_query,
                        "message": "Query executed successfully but returned no results",
                        "result_text": "No data found"
                    }
            except Exception as e:
                return {
                    "success": True,
                    "sql_query": sql_query,
                    "result_text": result_text
                }
        else:
            return result
            
    except Exception as e:
        return {"success": False, "error": f"Database query error: {str(e)}"}


def parse_query_result_to_dataframe(result_text: str, sql_query: str) -> Optional[pd.DataFrame]:
    """
    Parse query result text into DataFrame for visualization
    """
    try:
        # Result is usually in format: [(val1, val2), (val3, val4), ...]
        import ast
        
        # Try to evaluate as Python literal
        data = ast.literal_eval(result_text)
        
        if isinstance(data, list) and len(data) > 0:
            if isinstance(data[0], tuple):
                # Convert list of tuples to DataFrame
                # Extract column names from SQL query if possible
                df = pd.DataFrame(data)
                return df
            elif isinstance(data[0], dict):
                return pd.DataFrame(data)
        
        return None
    except Exception as e:
        st.warning(f"Could not parse result into DataFrame: {e}")
        return None


def visualize_query_result(result_text: str, sql_query: str) -> Optional[Any]:
    """
    Determine if data can be visualized and create appropriate chart
    """
    try:
        # Parse result into DataFrame
        df = parse_query_result_to_dataframe(result_text, sql_query)
        
        if df is None or df.empty or len(df) == 0:
            return None
        
        # Determine chart type based on data structure
        numeric_cols = df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
        
        # If no column names, use generic names
        if all(isinstance(col, int) for col in df.columns):
            df.columns = [f'col_{i}' for i in range(len(df.columns))]
            numeric_cols = df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
        
        categorical_cols = [col for col in df.columns if col not in numeric_cols]
        
        # Bar chart: 1 categorical + 1 numeric
        if len(categorical_cols) >= 1 and len(numeric_cols) >= 1:
            fig = px.bar(
                df, 
                x=categorical_cols[0], 
                y=numeric_cols[0],
                title=f"{numeric_cols[0]} by {categorical_cols[0]}",
                labels={categorical_cols[0]: str(categorical_cols[0]).title(), numeric_cols[0]: str(numeric_cols[0]).title()}
            )
            return fig
        
        # Line chart: If there's a time/date column
        if len(numeric_cols) >= 1:
            if any('date' in str(col).lower() or 'time' in str(col).lower() for col in df.columns):
                date_col = [col for col in df.columns if 'date' in str(col).lower() or 'time' in str(col).lower()][0]
                fig = px.line(
                    df,
                    x=date_col,
                    y=numeric_cols[0],
                    title=f"{numeric_cols[0]} over {date_col}",
                    labels={date_col: str(date_col).title(), numeric_cols[0]: str(numeric_cols[0]).title()}
                )
                return fig
        
        # Pie chart: 1 categorical + 1 numeric, limited categories
        if len(categorical_cols) >= 1 and len(numeric_cols) >= 1 and len(df) <= 10:
            fig = px.pie(
                df,
                names=categorical_cols[0],
                values=numeric_cols[0],
                title=f"Distribution of {numeric_cols[0]}"
            )
            return fig
        
        # Scatter plot: 2+ numeric columns
        if len(numeric_cols) >= 2:
            fig = px.scatter(
                df,
                x=numeric_cols[0],
                y=numeric_cols[1],
                title=f"{numeric_cols[1]} vs {numeric_cols[0]}",
                labels={numeric_cols[0]: str(numeric_cols[0]).title(), numeric_cols[1]: str(numeric_cols[1]).title()}
            )
            return fig
        
        return None
        
    except Exception as e:
        st.warning(f"Could not create visualization: {e}")
        return None


def extract_personal_data(text: str, llm: ChatOllama) -> Optional[Dict]:
    """
    Use LLM to extract personal data from text
    Returns dict with personal info if found, None otherwise
    """
    # Limit text to avoid token issues
    text_sample = text[:3000] if len(text) > 3000 else text
    
    prompt = f"""Analyze the following text and extract ANY personal information if it exists.

This text might be a resume, CV, recommendation letter, personal profile, or any document containing personal information.

Personal information includes:
- Name (full name, first name, last name)
- Email address
- Phone number
- Physical address (street, city, state, zip, country)
- Date of birth or age
- Social security number or ID numbers
- Occupation or job title
- Company or organization name
- Educational background (university, degree, graduation year)
- Work experience
- Skills or certifications
- LinkedIn profile or social media
- Any other identifying personal details

Text to analyze:
{text_sample}

IMPORTANT: If this is a resume, CV, recommendation letter, or contains any professional/personal information about a specific person, set has_personal_data to TRUE.

Respond ONLY with valid JSON in this exact format:
{{"has_personal_data": true, "data": {{"name": "John Doe", "email": "john@example.com", "occupation": "Software Engineer", ...}}}}

OR if absolutely NO personal data exists:
{{"has_personal_data": false}}

JSON Response:"""
    
    try:
        # Use invoke without streaming for this extraction task
        response = llm.invoke(prompt)
        result = response.content.strip()
        
        # Remove markdown code blocks if present
        if result.startswith("```"):
            result = result.split("```")[1]
            if result.startswith("json"):
                result = result[4:]
        result = result.strip()
        
        # Parse JSON response
        import json
        data = json.loads(result)
        
        if data.get("has_personal_data", False):
            return data.get("data", {})
        return None
        
    except json.JSONDecodeError as e:
        st.warning(f"Could not parse personal data response: {e}")
        st.text(f"Response was: {result[:200]}")
        return None
    except Exception as e:
        st.warning(f"Error extracting personal data: {e}")
        return None


def initialize_chroma_stores():
    """Initialize both long-term and short-term Chroma vector stores"""
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"  # Ollama embedding model
    )
    
    # Long-term memory for personal data
    long_term_store = Chroma(
        collection_name="long_term_memory",
        embedding_function=embeddings,
        persist_directory="./chroma_long_term"
    )
    
    # Short-term memory for general content
    short_term_store = Chroma(
        collection_name="short_term_memory",
        embedding_function=embeddings,
        persist_directory="./chroma_short_term"
    )
    
    return long_term_store, short_term_store


def process_uploaded_file(uploaded_file, llm: ChatOllama) -> str:
    """
    Process uploaded file, extract text, check for personal data,
    and store in appropriate memory
    """
    # Save uploaded file temporarily
    temp_path = f"./temp_{uploaded_file.name}"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Determine file type and use appropriate tool
    file_ext = uploaded_file.name.split(".")[-1].lower()
    extracted_text = ""
    
    try:
        if file_ext in ["pdf", "txt", "doc", "docx"]:
            result = process_file(temp_path)
            extracted_text = result.get("text", "")
        elif file_ext in ["wav", "mp3", "m4a", "ogg"]:
            result = process_audio(temp_path)
            extracted_text = result.get("text", "")
        elif file_ext in ["png", "jpg", "jpeg", "gif", "webp"]:
            result = process_image(temp_path)
            extracted_text = result.get("text", "")
        else:
            os.remove(temp_path)
            return f"Unsupported file type: {file_ext}"
        
        # Validate extracted text
        if not extracted_text or len(extracted_text.strip()) < 10:
            os.remove(temp_path)
            return f"⚠️ Could not extract meaningful text from {uploaded_file.name}"
        
        # Check for personal data using LLM
        st.info("🔍 Analyzing for personal data...")
        personal_data = extract_personal_data(extracted_text, llm)
        
        # Initialize Chroma stores if not already done
        if st.session_state.long_term_memory is None:
            long_term, short_term = initialize_chroma_stores()
            st.session_state.long_term_memory = long_term
            st.session_state.vector_store = short_term
        
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_text(extracted_text)
        
        # Filter out empty chunks
        chunks = [chunk.strip() for chunk in chunks if chunk.strip() and len(chunk.strip()) > 20]
        
        if not chunks:
            os.remove(temp_path)
            return f"⚠️ No valid text chunks extracted from {uploaded_file.name}"
        
        # Store in appropriate memory based on personal data detection
        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "source": uploaded_file.name,
                    "type": "personal_data" if personal_data else "general_content",
                    "personal_info": str(personal_data) if personal_data else "",
                    "chunk_index": i
                }
            )
            for i, chunk in enumerate(chunks)
        ]
        
        if personal_data:
            # Store ONLY in long-term memory
            try:
                st.session_state.long_term_memory.add_documents(documents)
                st.success(f"✅ Personal data detected! Stored {len(chunks)} chunks in long-term memory ONLY.")
                
                # Display extracted personal data
                with st.expander("🔐 Extracted Personal Information", expanded=True):
                    st.json(personal_data)
                    
            except Exception as e:
                st.error(f"Error storing in long-term memory: {e}")
                return f"❌ Error storing in long-term memory: {str(e)}"
        else:
            # Store ONLY in short-term memory
            try:
                st.session_state.vector_store.add_documents(documents)
                st.info(f"ℹ️ No personal data found. Stored {len(chunks)} chunks in short-term memory ONLY.")
            except Exception as e:
                st.error(f"Error storing in short-term memory: {e}")
                return f"❌ Error storing in short-term memory: {str(e)}"
        
        # Clean up temp file
        os.remove(temp_path)
        
        # Show preview of extracted text
        with st.expander("📄 Text Preview", expanded=False):
            st.text(extracted_text[:500] + "..." if len(extracted_text) > 500 else extracted_text)
        
        # Show storage details
        with st.expander("🔍 Storage Details", expanded=False):
            st.write(f"**Chunks created:** {len(chunks)}")
            st.write(f"**Storage location:** {'Long-term (Personal)' if personal_data else 'Short-term (General)'}")
            st.write(f"**First chunk preview:**")
            st.text(chunks[0][:200] + "..." if len(chunks[0]) > 200 else chunks[0])
        
        return f"✅ Successfully processed: {uploaded_file.name} ({len(chunks)} chunks created)"
        
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        st.error(f"Error details: {str(e)}")
        return f"❌ Error processing file: {str(e)}"


def perform_rag_search(query: str, k: int = 4) -> List[Document]:
    """
    Perform similarity search across both memory stores
    """
    results = []
    
    try:
        # Search long-term memory (personal data)
        if st.session_state.long_term_memory:
            try:
                # Check if collection has documents
                collection_count = st.session_state.long_term_memory._collection.count()
                if collection_count > 0:
                    long_term_docs = st.session_state.long_term_memory.similarity_search(
                        query, 
                        k=min(k//2, collection_count)  # Don't request more than available
                    )
                    results.extend(long_term_docs)
                    st.info(f"🔐 Found {len(long_term_docs)} chunks in long-term memory")
            except Exception as e:
                st.warning(f"Long-term memory search failed: {e}")
        
        # Search short-term memory (general content)
        if st.session_state.vector_store:
            try:
                # Check if collection has documents
                collection_count = st.session_state.vector_store._collection.count()
                if collection_count > 0:
                    short_term_docs = st.session_state.vector_store.similarity_search(
                        query, 
                        k=min(k//2, collection_count)  # Don't request more than available
                    )
                    results.extend(short_term_docs)
                    st.info(f"📄 Found {len(short_term_docs)} chunks in short-term memory")
            except Exception as e:
                st.warning(f"Short-term memory search failed: {e}")
    
    except Exception as e:
        st.error(f"RAG search error: {e}")
    
    # Show total results
    if results:
        st.success(f"✅ Total: {len(results)} relevant chunks retrieved")
    else:
        st.warning("⚠️ No relevant chunks found in knowledge base")
    
    return results


def create_agent():
    """
    Creates a LangChain agent with Ollama LLM (Phi3), memory, and custom tools
    """
    # Initialize Ollama LLM with Phi3 model
    llm = ChatOllama(
        model="phi3",
        temperature=0.7
    )
    
    # Define tools
    tools = [
        Tool(
            name="AudioProcessor",
            func=lambda x: str(process_audio(x)),
            description="Use this tool to transcribe audio files. Input should be the file path to an audio file (e.g., 'audio.wav'). Returns transcribed text."
        ),
        Tool(
            name="FileProcessor",
            func=lambda x: str(process_file(x)),
            description="Use this tool to extract text from documents. Input should be the file path to a PDF, TXT, or DOCX file. Returns extracted text content."
        ),
        Tool(
            name="ImageProcessor",
            func=lambda x: str(process_image(x)),
            description="Use this tool to analyze and describe images. Input should be the file path to an image file. Returns description and extracted text from the image."
        ),
        Tool(
            name="WebSearch",
            func=web_search,
            description="Use this tool to search the web for current information. Input should be a search query string. Returns relevant search results with sources."
        )
    ]
    
    # Create prompt template - Modified to handle context properly
    prefix = """You are a helpful AI assistant with access to various tools and a knowledge base from uploaded documents.

You have the following tools available:
- AudioProcessor: Transcribe audio files
- FileProcessor: Extract text from PDF, TXT, DOCX files
- ImageProcessor: Analyze and describe images, extract text from images
- WebSearch: Search the web for current information

When answering questions:
1. First, check if relevant information exists in the provided context from documents
2. If the user asks about database/data/records/tables/quantities, respond that you will query the database
3. If the user asks about a file that hasn't been uploaded yet, suggest they can use the appropriate tool
4. Use web search only if the answer is not in the context or needs current information
5. Always provide a clear Final Answer

IMPORTANT: You MUST follow this format:

Thought: [your reasoning about what to do]
Action: [the tool to use - must be one of: AudioProcessor, FileProcessor, ImageProcessor, WebSearch]
Action Input: [the input for the tool]
Observation: [the result from the tool]
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: [final reasoning]
Final Answer: [your answer to the user]

OR if no tools are needed:

Thought: [your reasoning]
Final Answer: [your answer to the user]

You have access to the following tools:"""
    
    suffix = """Begin!

Previous conversation:
{chat_history}

Question: {input}
{agent_scratchpad}"""
    
    prompt = ZeroShotAgent.create_prompt(
        tools=tools,
        prefix=prefix,
        suffix=suffix,
        input_variables=["input", "chat_history", "agent_scratchpad"]
    )
    
    # Initialize memory
    memory = ConversationBufferWindowMemory(
        k=5,
        memory_key="chat_history",
        return_messages=False
    )
    
    # Create LLM chain
    llm_chain = LLMChain(llm=llm, prompt=prompt)
    
    # Create agent
    agent = ZeroShotAgent(llm_chain=llm_chain, tools=tools)
    
    # Create agent executor
    agent_executor = AgentExecutor.from_agent_and_tools(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        max_iterations=10,  # Increased from 5 to allow more tool usage
        max_execution_time=None,  # No time limit
        handle_parsing_errors="Check your output and make sure it conforms to the format instructions!",
        return_intermediate_steps=False
    )
    
    return agent_executor, llm


def main():
    st.set_page_config(
        page_title="AI Document Assistant",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 AI Document Assistant with RAG")
    st.markdown("Upload documents, ask questions, and get intelligent answers!")
    
    # Sidebar for file upload
    with st.sidebar:
        st.header("📁 Upload Documents")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "txt", "doc", "docx", "wav", "mp3", "png", "jpg", "jpeg"],
            help="Supported: PDF, TXT, DOC, DOCX, Audio (WAV, MP3), Images (PNG, JPG)"
        )
        
        if uploaded_file:
            with st.spinner("Processing file..."):
                # Initialize agent if not done
                if st.session_state.agent_executor is None:
                    agent_executor, llm = create_agent()
                    st.session_state.agent_executor = agent_executor
                    st.session_state.llm = llm
                
                result = process_uploaded_file(uploaded_file, st.session_state.llm)
                st.success(result)
        
        st.markdown("---")
        st.header("🗄️ Database Connection")
        
        with st.expander("Configure Database", expanded=False):
            db_host = st.text_input("Host", value="localhost", key="db_host")
            db_user = st.text_input("User", value="root", key="db_user")
            db_password = st.text_input("Password", type="password", key="db_password")
            db_name = st.text_input("Database Name", key="db_name")
            db_port = st.number_input("Port", value=3306, key="db_port")
            
            if st.button("Connect to Database"):
                if db_user and db_password and db_name:
                    # Test connection
                    try:
                        db_uri = f"mysql+mysqlconnector://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
                        test_db = SQLDatabase.from_uri(db_uri)
                        
                        # Get table info as schema
                        schema_info = test_db.get_table_info()
                        table_names = test_db.get_usable_table_names()
                        
                        st.session_state.db_config = {
                            'host': db_host,
                            'user': db_user,
                            'password': db_password,
                            'database': db_name,
                            'port': db_port
                        }
                        
                        st.session_state.db_schema = {
                            'database': db_name,
                            'tables': table_names,
                            'schema_info': schema_info
                        }
                        
                        st.success("✅ Connected successfully!")
                        st.json({"database": db_name, "tables": table_names})
                    except Exception as e:
                        st.error(f"❌ Connection failed: {str(e)}")
                else:
                    st.warning("Please fill in all required fields")
        
        # Show connection status
        if st.session_state.db_config:
            st.success(f"🟢 Connected to: {st.session_state.db_config['database']}")
            if st.session_state.db_schema and 'tables' in st.session_state.db_schema:
                tables = st.session_state.db_schema['tables']
                # Handle both list and dict formats
                if isinstance(tables, list):
                    table_list = tables
                elif isinstance(tables, dict):
                    table_list = list(tables.keys())
                else:
                    table_list = []
                
                if table_list:
                    st.info(f"📊 Tables: {', '.join(table_list)}")
        
        st.markdown("---")
        st.markdown("### 💾 Memory Status")
        if st.session_state.long_term_memory:
            long_count = st.session_state.long_term_memory._collection.count()
            st.metric("Long-term (Personal)", f"{long_count} chunks")
        if st.session_state.vector_store:
            short_count = st.session_state.vector_store._collection.count()
            st.metric("Short-term (General)", f"{short_count} chunks")
        
        if st.button("🗑️ Clear All Memory"):
            st.session_state.long_term_memory = None
            st.session_state.vector_store = None
            st.session_state.chat_history = []
            st.rerun()
    
    # Main chat interface
    st.header("💬 Chat")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        # Initialize agent if not done
        if st.session_state.agent_executor is None:
            agent_executor, llm = create_agent()
            st.session_state.agent_executor = agent_executor
            st.session_state.llm = llm
        
        # Add user message to chat
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Perform RAG search
        with st.spinner("Searching knowledge base..."):
            relevant_docs = perform_rag_search(prompt, k=4)
            
            # Show retrieved chunks for debugging
            if relevant_docs:
                with st.expander(f"🔍 Retrieved {len(relevant_docs)} chunks", expanded=False):
                    for i, doc in enumerate(relevant_docs):
                        st.write(f"**Chunk {i+1}** (from {doc.metadata.get('source', 'Unknown')})")
                        st.text(doc.page_content[:200] + "...")
                        st.write("---")
        
        # Check if this is a database query FIRST
        is_db_query = any(keyword in prompt.lower() for keyword in [
            'database', 'table', 'query', 'select', 'show', 'count', 'get', 
            'find', 'list', 'records', 'data', 'customers', 'orders', 'users',
            'quantité', 'quantite', 'produite', 'ligne', 'shop_floor', 'production'
        ])
        
        # If it's a database query and we're connected, execute directly
        if is_db_query and st.session_state.db_config:
            with st.chat_message("assistant"):
                with st.spinner("🗄️ Querying database..."):
                    try:
                        # Process database query DIRECTLY
                        db_result = query_database_with_nl(
                            prompt, 
                            st.session_state.db_config, 
                            st.session_state.llm
                        )
                        
                        if db_result.get('success'):
                            # Show SQL query
                            with st.expander("🔍 Generated SQL Query", expanded=True):
                                st.code(db_result.get('sql_query', ''), language='sql')
                            
                            # Show raw result
                            result_text = db_result.get('result_text', db_result.get('data', ''))
                            
                            if result_text and result_text != "[]" and result_text != "No data found":
                                st.success("✅ Query executed successfully!")
                                
                                # Display raw result
                                st.text("Results:")
                                st.code(result_text)
                                
                                # Try to parse and show as DataFrame
                                df = parse_query_result_to_dataframe(result_text, db_result.get('sql_query', ''))
                                if df is not None and not df.empty:
                                    st.dataframe(df, use_container_width=True)
                                
                                # Try to visualize
                                fig = visualize_query_result(result_text, db_result.get('sql_query', ''))
                                if fig:
                                    st.plotly_chart(fig, use_container_width=True)
                                else:
                                    st.info("💡 Data displayed in table format (no chart available for this query)")
                                
                                # Generate natural language response
                                final_response = f"Here are the results from the database:\n\n{result_text}"
                                st.markdown(final_response)
                                st.session_state.chat_history.append({"role": "assistant", "content": final_response})
                            else:
                                message = db_result.get('message', 'Query returned no results')
                                st.info(message)
                                st.markdown(f"Database query executed. {message}")
                                st.session_state.chat_history.append({"role": "assistant", "content": message})
                        else:
                            error_msg = db_result.get('error', 'Database query failed')
                            st.error(f"❌ {error_msg}")
                            error_response = f"I encountered an error querying the database: {error_msg}"
                            st.markdown(error_response)
                            st.session_state.chat_history.append({"role": "assistant", "content": error_response})
                    
                    except Exception as e:
                        error_msg = f"Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({"role": "assistant", "content": error_msg})
            
            # Skip the agent execution since we handled it
            return
        
        # Get response from agent with context and streaming (for non-database queries)
        with st.chat_message("assistant"):
            # Create a container for streaming output
            response_container = st.empty()
            status_container = st.container()
            
            # Create callback handler for streaming
            callback_handler = StreamlitCallbackHandler(status_container)
            
            with st.spinner("Processing..."):
                try:
                    # Prepend context to the user query if documents exist
                    augmented_prompt = prompt
                    
                    if relevant_docs:
                        context_text = "\n\n".join([
                            f"[Document: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
                            for doc in relevant_docs
                        ])
                        augmented_prompt = f"""Use the following context from uploaded documents to help answer the question. If the context doesn't contain relevant information, you can use other tools or your knowledge.

Context:
{context_text}

Question: {prompt}"""
                    
                    # Run agent with streaming callback
                    response = st.session_state.agent_executor.run(
                        input=augmented_prompt,
                        callbacks=[callback_handler]
                    )
                    
                    # Display final response
                    response_container.markdown(response)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    response_container.error(error_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_msg})


if __name__ == "__main__":
    main()