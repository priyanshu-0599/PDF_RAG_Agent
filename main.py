"""Main entry point for the PDF RAG Agents Streamlit application.

This module sets up the multi-page navigation and configuration.
"""

import streamlit as st
from dotenv import load_dotenv

from chatbot_ui import chat_page
from ingestion_ui import ingestion_page

# Load environment variables
load_dotenv()

# Global Configuration
st.set_page_config(page_title="proCS AI Search", page_icon="🤖", layout="centered")

# Define pages for navigation
pages = {
    "Navigation": [
        st.Page(chat_page, title="Home Page", icon="🏠"),
        st.Page(ingestion_page, title="PDF Data Upload", icon="📂"),
    ]
}

# Initialize and run navigation
pg = st.navigation(pages)
pg.run()
