import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import anthropic
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Claude Code Codebase Q&A",
    page_icon="🔍",
    layout="wide",
)

st.title("Claude Code Codebase Q&A")
st.caption(
    "Ask questions about the Claude Code source code. "
    "Answers are grounded in the actual repository — retrieved sources shown on the right."
)


@st.cache_resource(show_spinner="Loading models...")
def load_resources():
    # all-mpnet-base-v2: stronger retrieval than all-MiniLM-L6-v2, still fully local
    # Must match the model used in 01_ingest.ipynb — different models = different vector spaces
    model = SentenceTransformer("all-mpnet-base-v2")
    chroma = chromadb.PersistentClient(path="chromadb")
    try:
        collection = chroma.get_collection("claude_code_repo")
    except Exception:
        return model, None, None
    claude = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    return model, collection, claude


model, collection, claude = load_resources()

if collection is None:
    st.error(
        "No vector database found. "
        "Run `01_ingest.ipynb` first to clone and index the Claude Code repository."
    )
    st.stop()

question = st.text_input(
    "Your question:",
    placeholder="e.g. How do I use hooks? What slash commands are available?",
)

if question:
    with st.spinner("Searching codebase..."):
        q_vec = model.encode([question])
        results = collection.query(
            query_embeddings=q_vec.tolist(),
            n_results=3,
            include=["documents", "metadatas"],
        )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    retrieved_text = "\n\n---\n\n".join(docs)

    prompt = f"""You are a helpful assistant that answers questions about the Claude Code GitHub repository.
Use only the context below to answer. If the answer is not in the context, say so clearly.
Always cite which file your answer comes from.

Context:
{retrieved_text}

Question: {question}
"""

    col_answer, col_sources = st.columns([3, 2])

    with col_answer:
        st.subheader("Answer")
        with st.spinner("Generating..."):
            response = claude.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=600,
                messages=[{"role": "user", "content": prompt}],
            )
        st.markdown(response.content[0].text)

    with col_sources:
        st.subheader("Retrieved sources")
        for i, (doc, meta) in enumerate(zip(docs, metas)):
            with st.expander(f"**#{i + 1}** `{meta['source']}`"):
                ext = meta["source"].rsplit(".", 1)[-1] if "." in meta["source"] else "text"
                lang = {"py": "python", "ts": "typescript", "tsx": "typescript", "js": "javascript", "jsx": "javascript", "md": "markdown"}.get(ext, "text")
                st.code(doc, language=lang)