import streamlit as st
from src.okf.loader import load_authorized_okf_docs
from src.router.query import answer_query

st.set_page_config(
    page_title="NorthSea Energy | Permission-Aware OKF + RAG",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ NorthSea Energy Ltd. — Enterprise AI Assistant")
st.caption("Hybrid Architecture: Deterministic OKF Policies + Permission-Aware Qdrant RAG")

# Sidebar: Role-Based Access Control (RBAC) Simulator
with st.sidebar:
    st.header("🔐 RBAC Security Context")
    user_role = st.selectbox(
        "Simulate Logged-In Role:",
        options=["employee", "analyst", "legal", "hr_manager", "executive"],
        index=0,
    )
    st.info(f"Active Role: **`{user_role}`**")

    st.divider()
    st.subheader("📄 Authorized OKF Policies")
    authorized_docs = load_authorized_okf_docs("okf_bundle", user_role=user_role)
    if authorized_docs:
        for doc in authorized_docs:
            st.markdown(f"- **{doc.title}** (`{doc.department}`)")
    else:
        st.write("No OKF policies accessible.")

    st.divider()
    st.subheader("💡 Try These Test Queries")
    st.markdown(
        """
        - *What is the UK hybrid working policy and equipment allowance?*
        - *What was Q4 2026 Total Revenue and EBITDA?*
        - *What is the executive bonus percentage and clawback rule?*
        """
    )

# Main Query Interface
question = st.text_input(
    "Ask a question about company policies or financial reports:",
    placeholder="e.g., What was Q4 2026 Total Revenue and what is the executive bonus percentage?",
)

if st.button("Ask Assistant", type="primary") and question.strip():
    with st.spinner(f"Retrieving authorized OKF + RAG context for `{user_role}`..."):
        try:
            answer = answer_query(question, user_role=user_role)
            st.subheader("Response")
            st.markdown(answer)
        except Exception as e:
            st.error(f"Error: {e}")
