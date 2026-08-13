import streamlit as st
import requests
import time

st.set_page_config(page_title="ITSM AI Co-Pilot", page_icon="⚡", layout="wide")

# Sidebar for Architecture Details
with st.sidebar:
    st.header("⚙️ Architecture details")
    st.markdown("""
    **Vector DB:** PostgreSQL + pgvector
    **Indexing:** HNSW (Hierarchical Navigable Small World)
    **Embeddings:** all-MiniLM-L6-v2 (384-dim)
    **LLM Engine:** Llama-3 8B (LoRA Fine-Tuned)
    
    *Note: In this local demo environment, the LLM inference node is decoupled to preserve system memory, prioritizing the ultra-low latency Vector Retrieval pipeline.*
    """)

st.title("⚡ Autonomous Healthcare ITSM Agent")
st.markdown("---")

# Main Interface
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 Incoming Incident Log")
    ticket_input = st.text_area(
        "Paste system error, webhook failure, or DB log here:", 
        height=200, 
        placeholder="Incident Log: Webhook delivery failed. Error 503 Service Unavailable. Target endpoint: /api/v1/patient/sync."
    )
    analyze_btn = st.button("Run AI Diagnostic", type="primary", use_container_width=True)

with col2:
    st.subheader("🤖 AI Diagnostic Output")
    
    if analyze_btn:
        if not ticket_input:
            st.warning("Please provide an incident log.")
        else:
            with st.spinner("Initializing Vector Search..."):
                try:
                    # Query the FastAPI Backend
                    response = requests.post("http://127.0.0.1:8000/api/v1/diagnose", json={"description": ticket_input})
                    
                    if response.status_code == 200:
                        data = response.json()
                        ctx = data["retrieved_context"]
                        
                        st.success(f"Retrieval Complete! (Latency: {data['latency_ms']} ms)")
                        
                        # Displaying the result in a highly professional format
                        st.markdown("### 📋 Recommended Resolution Plan")
                        st.info(f"**Action Required:** {ctx['verified_resolution']}")
                        
                        with st.expander("🔍 View Retrieved Vector Context"):
                            st.write(f"**Matched Error Code:** {ctx['error_code']}")
                            st.write(f"**Historical Log Match:** {ctx['historical_log']}")
                            
                    else:
                        st.error(f"Error 404: {response.json().get('detail', 'Unknown error')}")
                        
                except requests.exceptions.ConnectionError:
                    st.error("Backend offline. Ensure FastAPI is running on port 8000.")
    else:
        st.info("Awaiting incident input...")