import streamlit as st
from typing import Set
from datetime import datetime
from src.main import run_llm
import streamlit.components.v1 as components


# Inject custom CSS for styling chat messages and layout
st.markdown("""
<style>
    html, body, [class*="stApp"] {
        background-color: #fff !important;
        font-family: 'Inter', 'Arial', 'Helvetica Neue', Helvetica, sans-serif;
        color: #222;
    }
    .chat-container {
        max-height: 60vh;
        overflow-y: auto;
        padding: 10px;
        border-radius: 10px;
        background-color: #f5f6fa;
        margin-bottom: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
        border: 1px solid #e0e0e0;
    }
    .chat-message {
        display: flex;
        margin: 10px 0;
        align-items: flex-start;
        animation: fadeIn 0.3s ease-in;
    }
    .chat-message.user {
        justify-content: flex-end;
    }
    .chat-message.assistant {
        justify-content: flex-start;
    }
    .chat-bubble {
        max-width: 70%;
        padding: 12px 18px;
        border-radius: 12px;
        margin: 5px;
        word-wrap: break-word;
        font-size: 1.05em;
        border: 1px solid #e0e0e0;
        background: #fff;
        color: #222;
        box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    }
    .chat-message.user .chat-bubble {
        background-color: #e8f5e9;
        color: #222;
        border: 1px solid #b2dfdb;
    }
    .chat-message.assistant .chat-bubble {
        background-color: #f0f4f8;
        color: #222;
        border: 1px solid #e0e0e0;
    }
    .chat-timestamp {
        font-size: 0.8em;
        color: #888;
        margin-top: 5px;
    }
    .stTextInput > div > div > input {
        border-radius: 8px;
        padding: 10px 15px;
        border: 1.5px solid #228B22;
        background: #f5f6fa;
        color: #222;
    }
    .stTextInput > div > div > input:focus {
        border-color: #006400;
        outline: none;
    }
    .stButton > button {
        border-radius: 8px;
        background-color: #228B22;
        color: white;
        border: none;
        font-weight: 600;
        transition: background 0.2s;
        padding: 8px 24px;
        font-size: 1em;
    }
    .stButton > button:hover {
        background-color: #006400;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (max-width: 600px) {
        .chat-bubble {
            max-width: 85%;
        }
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: #f5f6fa;
        border-right: 2px solid #e0e0e0;
    }
    .sidebar-content .selected, .sidebar-content a.active {
        color: #228B22 !important;
        font-weight: 700;
        background: #e8f5e9 !important;
        border-radius: 8px;
    }
    .sidebar-content a {
        color: #222;
        text-decoration: none;
        border-radius: 6px;
        padding: 4px 8px;
        transition: background 0.2s;
    }
    .sidebar-content a:hover {
        background: #e8f5e9;
        color: #228B22;
    }
    /* Section headers in sidebar */
    .sidebar-content h3, .sidebar-content h4 {
        color: #228B22;
        font-weight: 700;
        margin-top: 18px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Add sidebar with user profile
with st.sidebar:
    st.markdown('<div class="profile-section">', unsafe_allow_html=True)
    st.image("https://api.dicebear.com/9.x/initials/svg?seed=user&size=100", width=100)
    st.markdown('<div class="user-info">', unsafe_allow_html=True)
    st.markdown("### John Doe")
    st.markdown("john.doe@example.com")
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Add some additional sidebar content
    st.markdown("---")
    st.markdown("### Quick Links")
    st.markdown("- [Documentation](https://docs.streamlit.io)")
    st.markdown("- [GitHub](https://github.com)")
    st.markdown("- [Support](https://support.streamlit.io)")
    
    # Add app statistics
    st.markdown("---")
    st.markdown("### App Statistics")
    st.metric(label="Total Queries", value="42")
    st.metric(label="Active Users", value="15")

st.title("Langchain Documentation Finder")

# Initialize session state
if ("user_prompt_history" not in st.session_state
    and "user_chat_history" not in st.session_state
    and "timestamp_history" not in st.session_state
    and "chat_history" not in st.session_state):
    st.session_state["user_prompt_history"] = []
    st.session_state["user_chat_history"] = []
    st.session_state["timestamp_history"] = []
    st.session_state["chat_history"] = []

def create_sources_string(source_urls: Set[str]) -> str:
    if not source_urls:
        return ""
    sources_list = list(source_urls)
    sources_list.sort()
    sources_string = "Sources:\n"
    for i, source in enumerate(sources_list):
        sources_string += f"- {source}\n"
    return sources_string

# Input form with button for better control
with st.form(key="chat_form", clear_on_submit=True):
    prompt = st.text_input("Ask any question about Langchain", placeholder="Enter your prompt here...", key="prompt_input")
    submit_button = st.form_submit_button(label="Send")

if submit_button and prompt:
    with st.spinner("Checking your query..."):
        response = run_llm(query=prompt, chat_history=st.session_state["chat_history"])
        sources = set([source_docs.metadata["source"] for source_docs in response["source_documents"]])
        formatted_response = f"{response['result']}\n\n{create_sources_string(sources)}"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state["user_prompt_history"].append(prompt)
        st.session_state["user_chat_history"].append(formatted_response)
        st.session_state["timestamp_history"].append(timestamp)
        st.session_state["chat_history"].append(("human", prompt))
        st.session_state["chat_history"].append(("ai", response["result"]))
        
# Display chat history
if st.session_state["user_chat_history"]:
    with st.container():
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        for user_query, generated_response, timestamp in zip(
            st.session_state["user_prompt_history"],
            st.session_state["user_chat_history"],
            st.session_state["timestamp_history"],
        ):
            # User message
            st.markdown(
                f"""
                <div class="chat-message user">
                    <div class="chat-bubble">{user_query}</div>
                    <img src="https://api.dicebear.com/9.x/initials/svg?seed=user" class="avatar">
                </div>
                <div class="chat-timestamp" style="text-align: right;">{timestamp}</div>
                """,
                unsafe_allow_html=True,
            )
            # Assistant message
            st.markdown(
                f"""
                <div class="chat-message assistant">
                    <img src="https://api.dicebear.com/9.x/bottts/svg?seed=bot" class="avatar">
                    <div class="chat-bubble">{generated_response}</div>
                </div>
                <div class="chat-timestamp">{timestamp}</div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

# Auto-scroll to the latest message
st.markdown(
    """
    <script>
        const chatContainer = document.querySelector('.chat-container');
        chatContainer.scrollTop = chatContainer.scrollHeight;
    </script>
    """,
    unsafe_allow_html=True,
)