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

    .metric-card {
        background: #f7f8fa;
        padding: 18px;
        border-radius: 12px;
        text-align: center;
        border: 1px solid #e5e7eb;
    }

    .benchmark-title {
        font-size: 24px;
        font-weight: 650;
        margin-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD RAG SYSTEM
# ============================================================

@st.cache_resource
def load_rag():
    return RAGSystem()


rag = load_rag()


# ============================================================
# SESSION STATE
# ============================================================

if "benchmark_results" not in st.session_state:
    st.session_state.benchmark_results = []

if "last_index_stats" not in st.session_state:
    st.session_state.last_index_stats = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📄 PDF Scanner")

    st.write(
        "Upload PDFs, configure chunking, "
        "and ask questions using RAG."
    )

    st.divider()

    # --------------------------------------------------------
    # PDF UPLOAD
    # --------------------------------------------------------

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:

        st.write(
            f"**{len(uploaded_files)} PDF(s) selected**"
        )

        for file in uploaded_files:
            st.caption(f"📄 {file.name}")

    st.divider()

    # --------------------------------------------------------
    # CHUNKING SETTINGS
    # --------------------------------------------------------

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
        max_value=1000,
        value=100,
        step=50,
        help="Number of characters shared between consecutive chunks.",
    )

    # Prevent invalid configuration
    if chunk_overlap >= chunk_size:

        st.warning(
            "Chunk overlap must be smaller than chunk size."
        )

    st.caption(
        f"Current configuration: "
        f"**{chunk_strategy} | "
        f"{chunk_size} / {chunk_overlap}**"
    )

    st.divider()

    # --------------------------------------------------------
    # INDEX BUTTON
    # --------------------------------------------------------

    if uploaded_files:

        if st.button(
            "🔍 Index Documents",
            use_container_width=True,
            type="primary",
        ):

            if chunk_overlap >= chunk_size:

                st.error(
                    "Chunk overlap must be smaller than chunk size."
                )

            else:

                with st.spinner(
                    "Reading, chunking and indexing PDFs..."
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

                        # Add benchmark result
                        st.session_state.benchmark_results.append(
                            {
                                "Strategy": chunk_strategy,
                                "Chunk Size": chunk_size,
                                "Overlap": chunk_overlap,
                                "Chunks": stats["chunks"],
                                "Pages": stats["pages"],
                                "Index Time (s)": round(
                                    total_time,
                                    3
                                ),
                            }
                        )

                        st.success(
                            "Documents indexed successfully!"
                        )

                    except Exception as e:

                        st.error(
                            f"Indexing failed: {e}"
                        )

    # --------------------------------------------------------
    # DATABASE STATS
    # --------------------------------------------------------

    st.divider()

    st.metric(
        "Indexed Chunks",
        rag.get_stats(),
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-title">PDF Scanner RAG</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "Ask questions about your uploaded documents "
    "and experiment with different chunking strategies."
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# CURRENT CONFIGURATION
# ============================================================

if st.session_state.last_index_stats:

    stats = st.session_state.last_index_stats

    st.subheader("📊 Current Configuration")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Chunk Strategy",
            stats["strategy"],
        )

    with col2:
        st.metric(
            "Chunk Size",
            stats["chunk_size"],
        )

    with col3:
        st.metric(
            "Overlap",
            stats["chunk_overlap"],
        )

    with col4:
        st.metric(
            "Chunks",
            stats["chunks"],
        )

    st.caption(
        f"Indexing time: **{stats['total_time']} seconds**"
    )


# ============================================================
# BENCHMARK SECTION
# ============================================================

if st.session_state.benchmark_results:

    st.markdown(
        '<div class="benchmark-title">'
        "🏁 Chunking Benchmark"
        "</div>",
        unsafe_allow_html=True,
    )

    st.write(
        "Compare the indexing performance of different "
        "chunk sizes, overlaps and strategies."
    )

    st.dataframe(
        st.session_state.benchmark_results,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # FASTEST CONFIGURATION
    # --------------------------------------------------------

    results = st.session_state.benchmark_results

    fastest = min(
        results,
        key=lambda x: x["Index Time (s)"]
    )

    st.success(
        f"🏆 Fastest configuration: "
        f"**{fastest['Strategy']} | "
        f"Chunk Size {fastest['Chunk Size']} | "
        f"Overlap {fastest['Overlap']}** "
        f"— {fastest['Index Time (s)']} seconds"
    )

    if st.button(
        "🗑️ Clear Benchmark Results"
    ):

        st.session_state.benchmark_results = []

        st.rerun()


# ============================================================
# QUESTION
# ============================================================

st.divider()

question = st.chat_input(
    "Ask something about your PDFs..."
)


# ============================================================
# RAG QUERY
# ============================================================

if question:

    # --------------------------------------------------------
    # USER MESSAGE
    # --------------------------------------------------------

    with st.chat_message("user"):

        st.write(question)

    # --------------------------------------------------------
    # ASSISTANT
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        # ----------------------------------------------------
        # RETRIEVAL
        # ----------------------------------------------------

        with st.spinner(
            "🔎 Searching your documents..."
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

        # ----------------------------------------------------
        # NO RESULTS
        # ----------------------------------------------------

        if not retrieved:

            st.warning(
                "No indexed documents found. "
                "Upload PDFs and click "
                "**Index Documents** first."
            )

        else:

            # ------------------------------------------------
            # RETRIEVAL METRICS
            # ------------------------------------------------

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

            # ------------------------------------------------
            # RETRIEVED CONTEXT
            # ------------------------------------------------

            st.write(
                "### 📚 Retrieved Context"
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

                with st.expander(
                    f"{i}. {source} — Page {page}"
                ):

                    st.write(
                        document["text"]
                    )

            st.divider()

            # ------------------------------------------------
            # GENERATE ANSWER
            # ------------------------------------------------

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

                    st.markdown(
                        "### 💡 Answer"
                    )

                    st.write(answer)

                    # ------------------------------------------------
                    # PERFORMANCE
                    # ------------------------------------------------

                    st.caption(
                        f"Retrieval: "
                        f"{retrieval_time:.3f}s"
                        f"  •  "
                        f"LLM Generation: "
                        f"{generation_time:.3f}s"
                    )

                except Exception as e:

                    st.error(
                        f"LLM generation failed: {e}"
                    )