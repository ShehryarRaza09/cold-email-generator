"""
Cold Email Generator - Streamlit Application
Main interface for generating personalized cold emails
"""

import streamlit as st
import os
from dotenv import load_dotenv
import logging

from portfolio_loader import PortfolioLoader
from chroma_db import ChromaDBManager
from email_generator import EmailGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Cold Email Generator",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #0066cc;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .portfolio-item {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .email-preview {
        background-color: #ffffff;
        border: 2px solid #0066cc;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-top: 1rem;
        white-space: pre-wrap;
    }
    .stButton button {
        width: 100%;
        background-color: #0066cc;
        color: white;
        font-weight: bold;
    }
    .stButton button:hover {
        background-color: #004d99;
    }
    </style>
""", unsafe_allow_html=True)

def initialize_components():
    """Initialize and cache components"""
    if 'initialized' not in st.session_state:
        try:
            # Initialize Portfolio Loader
            loader = PortfolioLoader()
            portfolio_items = loader.load_portfolio()
            
            # Initialize ChromaDB
            chroma = ChromaDBManager()
            
            # Check if collection is empty and populate if needed
            stats = chroma.get_collection_stats()
            if stats['total_items'] == 0:
                with st.spinner("Initializing portfolio database..."):
                    texts = loader.get_portfolio_texts()
                    metadatas = loader.get_metadata()
                    chroma.add_portfolio_items(texts, metadatas)
                    st.success("Portfolio database initialized!")
            
            # Initialize Email Generator
            email_gen = EmailGenerator()
            
            # Store in session state
            st.session_state.loader = loader
            st.session_state.chroma = chroma
            st.session_state.email_gen = email_gen
            st.session_state.initialized = True
            st.session_state.portfolio_items = portfolio_items
            
            logger.info("All components initialized successfully")
            
        except Exception as e:
            st.error(f"Error initializing components: {str(e)}")
            logger.error(f"Initialization error: {e}")
            return False
    
    return True

def main():
    """Main application entry point"""
    
    # Header
    st.markdown('<h1 class="main-header">✉️ AI Cold Email Generator</h1>', 
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Generate personalized cold emails for job applications using AI</p>', 
                unsafe_allow_html=True)
    
    # Initialize components
    if not initialize_components():
        st.stop()
    
    # Sidebar - Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Enter your OpenAI API key. If not provided, uses .env file",
            value=os.getenv("OPENAI_API_KEY", "")
        )
        
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            
        st.divider()
        
        # Model selection
        model = st.selectbox(
            "Model",
            [
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
            ]
        )
        
        # Temperature
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Higher values make output more creative"
        )
        
        # Number of portfolio items to retrieve
        n_results = st.slider(
            "Number of portfolio items to retrieve",
            min_value=1,
            max_value=5,
            value=3,
            help="How many relevant portfolio items to use"
        )
        
        st.divider()
        
        # Statistics
        st.subheader("📊 Statistics")
        stats = st.session_state.chroma.get_collection_stats()
        st.write(f"**Portfolio Items:** {stats['total_items']}")
        st.write(f"**Collection:** {stats['collection_name']}")
        
        st.divider()
        
        # Reset button
        if st.button("🔄 Reset Portfolio Database", type="secondary"):
            with st.spinner("Resetting database..."):
                st.session_state.chroma.clear_collection()
                texts = st.session_state.loader.get_portfolio_texts()
                metadatas = st.session_state.loader.get_metadata()
                st.session_state.chroma.add_portfolio_items(texts, metadatas)
                st.success("Database reset successfully!")
    
    # Main content - Two columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Job Description")
        st.write("Paste the job description below:")
        
        job_description = st.text_area(
            "Job Description",
            height=300,
            placeholder="Paste the job description here...",
            help="Paste the full job description to generate a tailored email"
        )
        
        # Add sample job description button
        if st.button("📋 Load Sample Job Description"):
            sample_jd = """Senior Python Developer - AI/ML

We are seeking an experienced Senior Python Developer to join our AI team. The ideal candidate will have:

Requirements:
- 5+ years of experience with Python
- Strong experience with AI/ML frameworks (LangChain, OpenAI, TensorFlow)
- Experience with vector databases (ChromaDB, Pinecone)
- Knowledge of cloud platforms (AWS, GCP)
- Excellent problem-solving skills
- Strong communication and teamwork abilities

Responsibilities:
- Develop and maintain AI-powered applications
- Design and implement machine learning models
- Optimize system performance and scalability
- Collaborate with cross-functional teams
- Mentor junior developers

Nice to have:
- Experience with Streamlit
- Knowledge of DevOps practices
- Contributions to open-source projects"""
            
            job_description = sample_jd
            st.session_state.job_desc = job_description
            st.rerun()
        
        # Generate button
        generate_btn = st.button(
            "🚀 Generate Email", 
            type="primary",
            disabled=not job_description
        )
    
    with col2:
        st.subheader("📧 Generated Email")
        
        if generate_btn and job_description:
            with st.spinner("Generating personalized email..."):
                try:
                    # Get relevant portfolio items
                    results = st.session_state.chroma.query_similar(
                        job_description, 
                        n_results=n_results
                    )
                    
                    # Generate email
                    email = st.session_state.email_gen.generate_email_with_context(
                        job_description, 
                        results
                    )
                    
                    # Display results
                    st.success("Email generated successfully!")
                    
                    # Display relevant portfolio items
                    st.subheader("📂 Relevant Portfolio Items")
                    
                    if results and 'metadatas' in results:
                        metadatas = results['metadatas'][0]
                        for i, metadata in enumerate(metadatas):
                            with st.expander(f"📁 {metadata.get('project', 'Project')}"):
                                st.write(f"**Role:** {metadata.get('role', 'N/A')}")
                                st.write(f"**Tech Stack:** {', '.join(metadata.get('tech_stack', []))}")
                                if i < len(results['documents'][0]):
                                    st.write(f"**Description:** {results['documents'][0][i]}")
                    
                    # Display email
                    st.subheader("✉️ Your Email")
                    st.markdown('<div class="email-preview">', unsafe_allow_html=True)
                    st.write(email)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Download button
                    st.download_button(
                        label="📥 Download Email",
                        data=email,
                        file_name="cold_email.txt",
                        mime="text/plain"
                    )
                    
                    # Copy to clipboard button
                    if st.button("📋 Copy to Clipboard"):
                        st.write("Email copied to clipboard!")
                        st.session_state.copied_email = email
                    
                except Exception as e:
                    st.error(f"Error generating email: {str(e)}")
                    logger.error(f"Email generation error: {e}")
        
        elif generate_btn and not job_description:
            st.warning("Please enter a job description first.")
    
    # Portfolio Management Section
    st.divider()
    st.subheader("📚 Portfolio Management")
    
    tab1, tab2, tab3 = st.tabs(["View Portfolio", "Add/Edit Items", "Search Portfolio"])
    
    with tab1:
        if 'portfolio_items' in st.session_state:
            items = st.session_state.portfolio_items
            for item in items:
                with st.expander(f"📁 {item['project']}"):
                    col1, col2 = st.columns([1, 2])
                    with col1:
                        st.write(f"**Role:** {item['role']}")
                        st.write(f"**Tech Stack:** {', '.join(item['tech_stack'])}")
                    with col2:
                        st.write(f"**Description:** {item['description']}")
                        st.write(f"**Outcome:** {item['outcome']}")
    
    with tab2:
        st.info("To add or edit portfolio items, modify the `data/portfolio.json` file and reset the database.")
        st.code("""
        {
            "id": "6",
            "project": "Project Name",
            "tech_stack": ["Tech1", "Tech2"],
            "description": "Project description",
            "outcome": "Project outcome",
            "role": "Your role"
        }
        """, language="json")
        
        if st.button("🔄 Reset Database after Adding Items"):
            with st.spinner("Resetting database..."):
                st.session_state.chroma.clear_collection()
                texts = st.session_state.loader.get_portfolio_texts()
                metadatas = st.session_state.loader.get_metadata()
                st.session_state.chroma.add_portfolio_items(texts, metadatas)
                st.success("Database updated successfully!")
    
    with tab3:
        st.subheader("🔍 Search Portfolio")
        search_query = st.text_input("Enter search query", placeholder="e.g., Python AI project")
        
        if search_query:
            with st.spinner("Searching..."):
                results = st.session_state.chroma.query_similar(search_query, n_results=3)
                
                if results and 'metadatas' in results:
                    metadatas = results['metadatas'][0]
                    documents = results['documents'][0]
                    distances = results['distances'][0]
                    
                    for i, metadata in enumerate(metadatas):
                        with st.expander(f"📁 {metadata.get('project', 'Project')} (Score: {1 - distances[i]:.3f})"):
                            st.write(f"**Role:** {metadata.get('role', 'N/A')}")
                            st.write(f"**Tech Stack:** {', '.join(metadata.get('tech_stack', []))}")
                            st.write(f"**Description:** {documents[i] if i < len(documents) else 'N/A'}")
    
    # Footer
    st.divider()
    st.markdown(
        """
        <div style='text-align: center; color: #666; font-size: 0.8rem;'>
        Built with ❤️ using Streamlit, LangChain, and ChromaDB
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()