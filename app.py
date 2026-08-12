import streamlit as st
import time

from rag import RAGSystem


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PDF Scanner RAG",
    page_icon="📄",
    layout="wide",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 17px;
        color: #777;
        margin-bottom: 30px;
    }

    .benchmark-title {
        font-size: 24px;
        font-weight: 650;
        margin-top: 20px;
    }

    .pdf-card {
        background: #f7f8fa;
        padding: 10px 14px;
        border-radius: 10px;
        margin-bottom: 6px;
        border: 1px solid #e5e7eb;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD RAG
# ============================================================

@st.cache_resource
def load_rag():
    return RAGSystem()


rag = load_rag()


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "benchmark_results" not in st.session_state:
    st.session_state.benchmark_results = []

if "last_index_stats" not in st.session_state:
    st.session_state.last_index_stats = None

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📄 PDF Scanner")

    st.write(
        "Upload multiple PDFs and ask multiple "
        "questions using Retrieval-Augmented Generation."
    )

    st.divider()

    # ========================================================
    # MULTIPLE PDF UPLOAD
    # ========================================================

    st.subheader("📚 Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} PDF(s) selected"
        )

        for file in uploaded_files:

            st.markdown(
                f"""
                <div class="pdf-card">
                    📄 {file.name}
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ========================================================
    # CHUNKING SETTINGS
    # ========================================================

    st.divider()

    st.subheader("⚙️ Chunking Settings")

    chunk_strategy = st.selectbox(
        "Chunking Strategy",
        [
            "Recursive Character",
            "Character",
        ],
        index=0,
    )

    chunk_size = st.number_input(
        "Chunk Size",
        min_value=100,
        max_value=3000,
        value=700,
        step=100,
        help="Number of characters in each chunk.",
    )

    chunk_overlap = st.number_input(
        "Chunk Overlap",
        min_value=0,
        max_value=2000,
        value=100,
        step=50,
        help="Number of characters shared between chunks.",
    )

    if chunk_overlap >= chunk_size:

        st.warning(
            "Chunk overlap must be smaller than chunk size."
        )

    st.caption(
        f"Configuration: **{chunk_strategy} | "
        f"{chunk_size} / {chunk_overlap}**"
    )

    # ========================================================
    # INDEX BUTTON
    # ========================================================

    st.divider()

    if uploaded_files:

        if st.button(
            "🔍 Index All Documents",
            use_container_width=True,
            type="primary",
        ):

            if chunk_overlap >= chunk_size:

                st.error(
                    "Chunk overlap must be smaller than chunk size."
                )

            else:

                with st.spinner(
                    f"Indexing {len(uploaded_files)} PDF(s)..."
                ):

                    try:

                        start_time = time.perf_counter()

                        stats = rag.index_pdfs(
                            uploaded_files,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            chunk_strategy=chunk_strategy,
                        )

                        total_time = (
                            time.perf_counter()
                            - start_time
                        )

                        stats["total_time"] = round(
                            total_time,
                            3
                        )

                        stats["chunk_size"] = chunk_size
                        stats["chunk_overlap"] = chunk_overlap
                        stats["strategy"] = chunk_strategy

                        st.session_state.last_index_stats = stats

                        # Save indexed file names

                        st.session_state.indexed_files = [
                            file.name
                            for file in uploaded_files
                        ]

                        # Add benchmark result

                        st.session_state.benchmark_results.append(
                            {
                                "Strategy": chunk_strategy,
                                "Chunk Size": chunk_size,
                                "Overlap": chunk_overlap,
                                "Files": stats["files"],
                                "Pages": stats["pages"],
                                "Chunks": stats["chunks"],
                                "Index Time (s)": total_time,
                            }
                        )

                        st.success(
                            f"Successfully indexed "
                            f"{len(uploaded_files)} PDF(s)!"
                        )

                    except Exception as e:

                        st.error(
                            f"Indexing failed: {e}"
                        )

    # ========================================================
    # INDEXED FILES
    # ========================================================

    if st.session_state.indexed_files:

        st.divider()

        st.subheader("📂 Indexed PDFs")

        for filename in st.session_state.indexed_files:

            st.caption(
                f"✅ {filename}"
            )

    # ========================================================
    # DATABASE STATS
    # ========================================================

    st.divider()

    st.metric(
        "Indexed Chunks",
        rag.get_stats(),
    )

    # ========================================================
    # CLEAR CHAT
    # ========================================================

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-title">PDF Scanner RAG</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "Upload multiple PDFs and ask multiple questions "
    "across all your documents."
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# CURRENT INDEX CONFIGURATION
# ============================================================

if st.session_state.last_index_stats:

    stats = st.session_state.last_index_stats

    st.subheader("📊 Current Index Configuration")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:

        st.metric(
            "PDFs",
            stats["files"],
        )

    with col2:

        st.metric(
            "Pages",
            stats["pages"],
        )

    with col3:

        st.metric(
            "Chunks",
            stats["chunks"],
        )

    with col4:

        st.metric(
            "Chunk Size",
            stats["chunk_size"],
        )

    with col5:

        st.metric(
            "Overlap",
            stats["chunk_overlap"],
        )

    st.caption(
        f"Strategy: **{stats['strategy']}** "
        f"• Indexing Time: **{stats['total_time']}s**"
    )


# ============================================================
# CHUNKING BENCHMARK
# ============================================================

if st.session_state.benchmark_results:

    st.divider()

    st.markdown(
        '<div class="benchmark-title">'
        "🏁 Chunking Benchmark"
        "</div>",
        unsafe_allow_html=True,
    )

    st.write(
        "Compare the configurations used for indexing."
    )

    st.dataframe(
        st.session_state.benchmark_results,
        use_container_width=True,
        hide_index=True,
    )

    # Find fastest

    fastest = min(
        st.session_state.benchmark_results,
        key=lambda x: x["Index Time (s)"]
    )

    st.success(
        f"🏆 Fastest configuration: "
        f"**{fastest['Strategy']} | "
        f"Chunk Size {fastest['Chunk Size']} | "
        f"Overlap {fastest['Overlap']}** "
        f"— {fastest['Index Time (s)']:.3f}s"
    )

    if st.button(
        "🗑️ Clear Benchmark Results"
    ):

        st.session_state.benchmark_results = []

        st.rerun()


# ============================================================
# CHAT HISTORY
# ============================================================

st.divider()

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )

        # Show sources for assistant messages

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            st.markdown(
                "#### 📚 Sources"
            )

            for i, source in enumerate(
                message["sources"],
                start=1,
            ):

                filename = source.get(
                    "source",
                    "Unknown",
                )

                page = source.get(
                    "page",
                    "?",
                )

                distance = source.get(
                    "distance"
                )

                if distance is not None:

                    title = (
                        f"{i}. {filename} "
                        f"— Page {page} "
                        f"(distance: {distance:.4f})"
                    )

                else:

                    title = (
                        f"{i}. {filename} "
                        f"— Page {page}"
                    )

                with st.expander(title):

                    st.write(
                        source.get(
                            "text",
                            ""
                        )
                    )

            # Performance

            if message.get("retrieval_time") is not None:

                st.caption(
                    f"Retrieval: "
                    f"{message['retrieval_time']:.3f}s"
                    f" • "
                    f"LLM Generation: "
                    f"{message['generation_time']:.3f}s"
                    f" • "
                    f"Total: "
                    f"{message['total_time']:.3f}s"
                )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about your PDFs..."
)


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:

    # --------------------------------------------------------
    # Check documents
    # --------------------------------------------------------

    if rag.get_stats() == 0:

        st.warning(
            "No indexed documents found. "
            "Upload one or more PDFs and click "
            "**Index All Documents** first."
        )

        st.stop()

    # --------------------------------------------------------
    # Save user message
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    # Display immediately

    with st.chat_message("user"):

        st.write(question)

    # --------------------------------------------------------
    # Assistant response
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        # ====================================================
        # RETRIEVAL
        # ====================================================

        with st.spinner(
            "🔎 Searching all indexed PDFs..."
        ):

            retrieval_start = time.perf_counter()

            retrieved = rag.retrieve(
                question,
                k=5,
            )

            retrieval_time = (
                time.perf_counter()
                - retrieval_start
            )

        if not retrieved:

            answer = (
                "I could not find this information "
                "in the uploaded documents."
            )

            st.write(answer)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": [],
                    "retrieval_time": retrieval_time,
                    "generation_time": 0,
                    "total_time": retrieval_time,
                }
            )

        else:

            # =================================================
            # RETRIEVAL INFO
            # =================================================

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Retrieved Chunks",
                    len(retrieved),
                )

            with col2:

                st.metric(
                    "Retrieval Time",
                    f"{retrieval_time:.3f}s",
                )

            # =================================================
            # GENERATE ANSWER
            # =================================================

            with st.spinner(
                "🤖 Generating answer..."
            ):

                try:

                    generation_start = (
                        time.perf_counter()
                    )

                    answer = rag.generate_answer(
                        question,
                        retrieved,
                    )

                    generation_time = (
                        time.perf_counter()
                        - generation_start
                    )

                    total_time = (
                        retrieval_time
                        + generation_time
                    )

                    # -----------------------------------------
                    # ANSWER
                    # -----------------------------------------

                    st.markdown(
                        "### 💡 Answer"
                    )

                    st.write(answer)

                    # -----------------------------------------
                    # SOURCES
                    # -----------------------------------------

                    st.markdown(
                        "### 📚 Sources"
                    )

                    for i, document in enumerate(
                        retrieved,
                        start=1,
                    ):

                        source = document.get(
                            "source",
                            "Unknown",
                        )

                        page = document.get(
                            "page",
                            "?",
                        )

                        distance = document.get(
                            "distance"
                        )

                        if distance is not None:

                            title = (
                                f"{i}. {source} "
                                f"— Page {page} "
                                f"(distance: {distance:.4f})"
                            )

                        else:

                            title = (
                                f"{i}. {source} "
                                f"— Page {page}"
                            )

                        with st.expander(title):

                            st.write(
                                document["text"]
                            )

                    # -----------------------------------------
                    # PERFORMANCE
                    # -----------------------------------------

                    st.caption(
                        f"Retrieval: "
                        f"{retrieval_time:.3f}s"
                        f" • "
                        f"LLM Generation: "
                        f"{generation_time:.3f}s"
                        f" • "
                        f"Total: "
                        f"{total_time:.3f}s"
                    )

                    # -----------------------------------------
                    # SAVE ASSISTANT MESSAGE
                    # -----------------------------------------

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": retrieved,
                            "retrieval_time": retrieval_time,
                            "generation_time": generation_time,
                            "total_time": total_time,
                        }
                    )

                except Exception as e:

                    error_message = (
                        f"LLM generation failed: {e}"
                    )

                    st.error(error_message)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_message,
                            "sources": retrieved,
                            "retrieval_time": retrieval_time,
                            "generation_time": 0,
                            "total_time": retrieval_time,
                        }
                    )