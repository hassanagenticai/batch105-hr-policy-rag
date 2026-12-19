"""Streamlit app: ask questions about the HR policy documents."""
import streamlit as st

from rag_core import answer_question, build_retriever, llm_configured

st.set_page_config(page_title="HR Policy Assistant", page_icon="📘")


@st.cache_resource
def get_retriever():
    return build_retriever()


st.title("📘 HR Policy Assistant")
st.caption("Agentic AI — Batch 105 · retrieval-augmented Q&A over sample HR policies (fictional company)")
st.sidebar.write("Answer mode:", "LLM (API key found)" if llm_configured() else "Offline extractive")
st.sidebar.write("Try: *How many days of annual leave do I get?* or *What is the meal limit on trips?*")

question = st.text_input("Ask a policy question")
if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please type a question.")
    else:
        result = answer_question(question, get_retriever())
        st.markdown("### Answer")
        st.write(result["answer"])
        if result["sources"]:
            st.markdown("### Sources")
            for s in result["sources"]:
                with st.expander(f"{s['source']}  ·  score {s['score']}"):
                    st.write(s["text"])
