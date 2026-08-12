import os
import time

import chromadb
import ollama

from pypdf import PdfReader

from sentence_transformers import SentenceTransformer

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
)


# ============================================================
# CONFIGURATION
# ============================================================

DB_PATH = "./chroma_db"

COLLECTION_NAME = "pdf_documents"

# Current embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Current reasoning LLM
LLM_MODEL = "llama3.2:3b"


# ============================================================
# RAG SYSTEM
# ============================================================

class RAGSystem:

    def __init__(self):

        # ----------------------------------------------------
        # Load embedding model
        # ----------------------------------------------------

        print("=" * 60)
        print("Loading embedding model:")
        print(EMBEDDING_MODEL)
        print("=" * 60)

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        # ----------------------------------------------------
        # Initialize ChromaDB
        # ----------------------------------------------------

        print("Loading ChromaDB...")

        self.client = chromadb.PersistentClient(
            path=DB_PATH
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME
        )

        print("RAG system ready.")

        print(
            f"Existing chunks: {self.collection.count()}"
        )


    # ========================================================
    # PDF READING
    # ========================================================

    def read_pdf(self, uploaded_file):

        """
        Extract text from a Streamlit uploaded PDF.
        """

        temp_path = os.path.join(
            ".",
            uploaded_file.name
        )

        # ----------------------------------------------------
        # Save uploaded PDF temporarily
        # ----------------------------------------------------

        with open(temp_path, "wb") as f:

            f.write(
                uploaded_file.getbuffer()
            )

        # ----------------------------------------------------
        # Read PDF
        # ----------------------------------------------------

        reader = PdfReader(
            temp_path
        )

        documents = []

        # ----------------------------------------------------
        # Extract every page
        # ----------------------------------------------------

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text()

            if text and text.strip():

                documents.append(
                    {
                        "text": text,
                        "page": page_number,
                        "source": uploaded_file.name
                    }
                )

        # ----------------------------------------------------
        # Delete temporary file
        # ----------------------------------------------------

        try:

            os.remove(
                temp_path
            )

        except OSError:

            pass

        return documents


    # ========================================================
    # CHUNKING
    # ========================================================

    def chunk_documents(
        self,
        documents,
        chunk_size=700,
        chunk_overlap=100,
        chunk_strategy="Recursive Character"
    ):

        """
        Split PDF pages using the selected
        chunking strategy.
        """

        # ----------------------------------------------------
        # Validate configuration
        # ----------------------------------------------------

        if chunk_size <= 0:

            raise ValueError(
                "Chunk size must be greater than 0."
            )

        if chunk_overlap < 0:

            raise ValueError(
                "Chunk overlap cannot be negative."
            )

        if chunk_overlap >= chunk_size:

            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )


        # ----------------------------------------------------
        # Strategy 1
        # ----------------------------------------------------

        if chunk_strategy == "Recursive Character":

            splitter = RecursiveCharacterTextSplitter(

                chunk_size=chunk_size,

                chunk_overlap=chunk_overlap,

                separators=[
                    "\n\n",
                    "\n",
                    ". ",
                    " ",
                    ""
                ]
            )


        # ----------------------------------------------------
        # Strategy 2
        # ----------------------------------------------------

        elif chunk_strategy == "Character":

            splitter = CharacterTextSplitter(

                separator="\n",

                chunk_size=chunk_size,

                chunk_overlap=chunk_overlap,

                strip_whitespace=True
            )


        # ----------------------------------------------------
        # Unknown strategy
        # ----------------------------------------------------

        else:

            raise ValueError(
                f"Unknown chunking strategy: "
                f"{chunk_strategy}"
            )


        # ----------------------------------------------------
        # Create chunks
        # ----------------------------------------------------

        chunks = []

        for document in documents:

            split_texts = splitter.split_text(
                document["text"]
            )

            for text in split_texts:

                if text and text.strip():

                    chunks.append(
                        {
                            "text": text.strip(),

                            "page": document["page"],

                            "source": document["source"]
                        }
                    )

        return chunks


    # ========================================================
    # INDEX PDFs
    # ========================================================

    def index_pdfs(
        self,
        uploaded_files,
        chunk_size=700,
        chunk_overlap=100,
        chunk_strategy="Recursive Character"
    ):

        """
        Read PDFs, chunk them, generate embeddings
        and store them in ChromaDB.

        Returns indexing statistics.
        """

        indexing_start = time.perf_counter()

        all_documents = []


        # ----------------------------------------------------
        # READ PDFs
        # ----------------------------------------------------

        for uploaded_file in uploaded_files:

            print(
                f"Reading: {uploaded_file.name}"
            )

            documents = self.read_pdf(
                uploaded_file
            )

            all_documents.extend(
                documents
            )


        if not all_documents:

            raise ValueError(
                "No readable text was found "
                "in the uploaded PDFs."
            )


        # ----------------------------------------------------
        # CHUNK DOCUMENTS
        # ----------------------------------------------------

        print()
        print("Chunking configuration:")
        print(
            f"Strategy     : {chunk_strategy}"
        )
        print(
            f"Chunk size   : {chunk_size}"
        )
        print(
            f"Overlap      : {chunk_overlap}"
        )

        chunks = self.chunk_documents(

            all_documents,

            chunk_size=chunk_size,

            chunk_overlap=chunk_overlap,

            chunk_strategy=chunk_strategy
        )


        if not chunks:

            raise ValueError(
                "No text chunks were created "
                "from the PDFs."
            )


        print(
            f"Created {len(chunks)} chunks."
        )


        # ----------------------------------------------------
        # EXTRACT TEXT
        # ----------------------------------------------------

        texts = [

            chunk["text"]

            for chunk in chunks
        ]


        # ----------------------------------------------------
        # GENERATE EMBEDDINGS
        # ----------------------------------------------------

        print(
            "Generating embeddings..."
        )

        embedding_start = time.perf_counter()

        embeddings = self.embedding_model.encode(

            texts,

            normalize_embeddings=True,

            show_progress_bar=False
        )

        embedding_time = (
            time.perf_counter()
            - embedding_start
        )


        # ----------------------------------------------------
        # CREATE UNIQUE IDs
        # ----------------------------------------------------

        ids = []

        for i, chunk in enumerate(chunks):

            safe_source = (

                chunk["source"]

                .replace(" ", "_")

                .replace(".", "_")

                .replace("/", "_")

                .replace("\\", "_")
            )

            chunk_id = (

                f"{safe_source}_"

                f"page_{chunk['page']}_"

                f"chunk_{i}_"

                f"{chunk_size}_"

                f"{chunk_overlap}"
            )

            ids.append(
                chunk_id
            )


        # ----------------------------------------------------
        # METADATA
        # ----------------------------------------------------

        metadatas = [

            {
                "source": chunk["source"],

                "page": chunk["page"],

                "chunk_size": chunk_size,

                "chunk_overlap": chunk_overlap,

                "chunk_strategy": chunk_strategy
            }

            for chunk in chunks
        ]


        # ----------------------------------------------------
        # STORE IN CHROMADB
        # ----------------------------------------------------

        print(
            "Storing vectors in ChromaDB..."
        )

        self.collection.upsert(

            ids=ids,

            documents=texts,

            embeddings=embeddings.tolist(),

            metadatas=metadatas
        )


        # ----------------------------------------------------
        # TIMING
        # ----------------------------------------------------

        total_time = (
            time.perf_counter()
            - indexing_start
        )


        print()
        print("=" * 60)
        print("INDEXING COMPLETED")
        print("=" * 60)

        print(
            f"Files       : {len(uploaded_files)}"
        )

        print(
            f"Pages       : {len(all_documents)}"
        )

        print(
            f"Chunks      : {len(chunks)}"
        )

        print(
            f"Embedding   : {embedding_time:.3f}s"
        )

        print(
            f"Total time  : {total_time:.3f}s"
        )

        print("=" * 60)


        return {

            "files": len(uploaded_files),

            "pages": len(all_documents),

            "chunks": len(chunks),

            "embedding_time": round(
                embedding_time,
                3
            ),

            "total_time": round(
                total_time,
                3
            ),

            "chunk_size": chunk_size,

            "chunk_overlap": chunk_overlap,

            "strategy": chunk_strategy
        }


    # ========================================================
    # RETRIEVAL
    # ========================================================

    def retrieve(
        self,
        question,
        k=5
    ):

        """
        Retrieve the most relevant chunks
        for a question.
        """

        collection_count = (
            self.collection.count()
        )


        if collection_count == 0:

            return []


        # ----------------------------------------------------
        # Create query embedding
        # ----------------------------------------------------

        query_embedding = (
            self.embedding_model.encode(

                [question],

                normalize_embeddings=True
            )
        )


        # ----------------------------------------------------
        # Similarity search
        # ----------------------------------------------------

        results = self.collection.query(

            query_embeddings=
            query_embedding.tolist(),

            n_results=min(
                k,
                collection_count
            )
        )


        documents = results.get(
            "documents",
            [[]]
        )[0]


        metadatas = results.get(
            "metadatas",
            [[]]
        )[0]


        distances = results.get(
            "distances",
            [[]]
        )[0]


        retrieved = []


        for index, (
            document,
            metadata
        ) in enumerate(
            zip(
                documents,
                metadatas
            )
        ):

            distance = None

            if index < len(distances):

                distance = distances[index]


            retrieved.append(
                {
                    "text": document,

                    "source": metadata.get(
                        "source",
                        "Unknown"
                    ),

                    "page": metadata.get(
                        "page",
                        "?"
                    ),

                    "distance": distance
                }
            )


        return retrieved


    # ========================================================
    # BUILD CONTEXT
    # ========================================================

    def build_context(
        self,
        retrieved_documents
    ):

        """
        Convert retrieved documents into
        LLM context.
        """

        context_parts = []


        for i, document in enumerate(
            retrieved_documents,
            start=1
        ):

            context_parts.append(

                f"""
SOURCE {i}
File: {document['source']}
Page: {document['page']}

{document['text']}
"""
            )


        return "\n".join(
            context_parts
        )


    # ========================================================
    # LLM GENERATION
    # ========================================================

    def generate_answer(
        self,
        question,
        retrieved_documents
    ):

        """
        Generate a grounded answer using Ollama.
        """

        if not retrieved_documents:

            return (
                "I could not find this information "
                "in the uploaded documents."
            )


        # ----------------------------------------------------
        # Build context
        # ----------------------------------------------------

        context = self.build_context(
            retrieved_documents
        )


        # ----------------------------------------------------
        # Prompt
        # ----------------------------------------------------

        prompt = f"""
You are a PDF question-answering assistant.

Answer the user's question using ONLY the
information contained in the PDF context below.

STRICT RULES:

1. Use only the provided PDF context.

2. Do not use outside knowledge.

3. Do not invent information.

4. If the answer cannot be found in the context,
say exactly:

"I could not find this information in the uploaded documents."

5. Give a clear and concise answer.

6. Explain the answer when necessary.

7. Mention the source file and page when relevant.

8. Do not refer to the context as training data.

9. Do not pretend information exists in the PDFs
when it does not.

-------------------------
PDF CONTEXT
-------------------------

{context}

-------------------------
USER QUESTION
-------------------------

{question}

-------------------------
ANSWER
-------------------------
"""


        # ----------------------------------------------------
        # Ollama
        # ----------------------------------------------------

        response = ollama.chat(

            model=LLM_MODEL,

            messages=[

                {
                    "role": "user",

                    "content": prompt
                }

            ],

            options={

                "temperature": 0.1
            }
        )


        answer = (

            response["message"]["content"]
        )


        return answer.strip()


    # ========================================================
    # COMPLETE RAG PIPELINE
    # ========================================================

    def ask(
        self,
        question,
        k=5
    ):

        """
        Complete RAG pipeline:

        Question
             ↓
        Retrieval
             ↓
        Context
             ↓
        LLM
             ↓
        Answer
        """

        retrieval_start = time.perf_counter()

        retrieved_documents = self.retrieve(
            question,
            k=k
        )

        retrieval_time = (
            time.perf_counter()
            - retrieval_start
        )


        generation_start = time.perf_counter()

        answer = self.generate_answer(
            question,
            retrieved_documents
        )

        generation_time = (
            time.perf_counter()
            - generation_start
        )


        return {

            "answer": answer,

            "sources": retrieved_documents,

            "retrieval_time": round(
                retrieval_time,
                3
            ),

            "generation_time": round(
                generation_time,
                3
            ),

            "total_time": round(
                retrieval_time
                + generation_time,
                3
            )
        }


    # ========================================================
    # MODEL BENCHMARK
    # ========================================================

    def benchmark_models(
        self,
        question,
        models=None,
        k=5
    ):

        """
        Compare Ollama reasoning models using
        exactly the same retrieved context.
        """

        if models is None:

            models = [
                "llama3.2:3b",
                "llama3.1:latest"
            ]


        # ----------------------------------------------------
        # Retrieve ONCE
        # ----------------------------------------------------

        retrieved = self.retrieve(
            question,
            k=k
        )


        if not retrieved:

            return []


        context = self.build_context(
            retrieved
        )


        results = []


        # ----------------------------------------------------
        # Test each model
        # ----------------------------------------------------

        for model in models:

            print(
                f"Testing LLM: {model}"
            )


            prompt = f"""
You are a PDF question-answering assistant.

Answer the question using ONLY the PDF context.

If the answer is not present, say:

"I could not find this information in the uploaded documents."

Be concise and accurate.

PDF CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""


            start_time = time.perf_counter()


            try:

                response = ollama.chat(

                    model=model,

                    messages=[

                        {
                            "role": "user",

                            "content": prompt
                        }

                    ],

                    options={
                        "temperature": 0.1
                    }
                )


                elapsed = (
                    time.perf_counter()
                    - start_time
                )


                answer = (

                    response["message"]["content"]
                    .strip()
                )


                results.append(

                    {
                        "llm": model,

                        "llm_time": round(
                            elapsed,
                            4
                        ),

                        "answer": answer,

                        "status": "Success"
                    }
                )


            except Exception as e:

                elapsed = (
                    time.perf_counter()
                    - start_time
                )


                results.append(

                    {
                        "llm": model,

                        "llm_time": round(
                            elapsed,
                            4
                        ),

                        "answer": str(e),

                        "status": "Failed"
                    }
                )


        return results


    # ========================================================
    # CHUNKING BENCHMARK
    # ========================================================

    def benchmark_chunking(
        self,
        uploaded_files,
        configurations
    ):

        """
        Benchmark different chunking configurations.

        configurations should contain dictionaries such as:

        {
            "strategy": "Recursive Character",
            "chunk_size": 500,
            "chunk_overlap": 50
        }
        """

        results = []


        # ----------------------------------------------------
        # Read PDFs ONCE
        # ----------------------------------------------------

        all_documents = []


        for uploaded_file in uploaded_files:

            documents = self.read_pdf(
                uploaded_file
            )

            all_documents.extend(
                documents
            )


        if not all_documents:

            raise ValueError(
                "No readable text was found "
                "in the uploaded PDFs."
            )


        # ----------------------------------------------------
        # Test configurations
        # ----------------------------------------------------

        for configuration in configurations:

            strategy = configuration.get(
                "strategy",
                "Recursive Character"
            )

            chunk_size = configuration.get(
                "chunk_size",
                700
            )

            chunk_overlap = configuration.get(
                "chunk_overlap",
                100
            )


            start_time = time.perf_counter()


            try:

                chunks = self.chunk_documents(

                    all_documents,

                    chunk_size=chunk_size,

                    chunk_overlap=chunk_overlap,

                    chunk_strategy=strategy
                )


                texts = [

                    chunk["text"]

                    for chunk in chunks
                ]


                # ------------------------------------------------
                # Embedding timing
                # ------------------------------------------------

                embedding_start = (
                    time.perf_counter()
                )


                embeddings = (
                    self.embedding_model.encode(

                        texts,

                        normalize_embeddings=True,

                        show_progress_bar=False
                    )
                )


                embedding_time = (
                    time.perf_counter()
                    - embedding_start
                )


                total_time = (
                    time.perf_counter()
                    - start_time
                )


                results.append(

                    {
                        "Strategy": strategy,

                        "Chunk Size": chunk_size,

                        "Overlap": chunk_overlap,

                        "Chunks": len(chunks),

                        "Embedding Time (s)": round(
                            embedding_time,
                            3
                        ),

                        "Total Time (s)": round(
                            total_time,
                            3
                        ),

                        "Status": "Success"
                    }
                )


            except Exception as e:

                total_time = (
                    time.perf_counter()
                    - start_time
                )


                results.append(

                    {
                        "Strategy": strategy,

                        "Chunk Size": chunk_size,

                        "Overlap": chunk_overlap,

                        "Chunks": 0,

                        "Embedding Time (s)": 0,

                        "Total Time (s)": round(
                            total_time,
                            3
                        ),

                        "Status": f"Failed: {e}"
                    }
                )


        return results


    # ========================================================
    # DATABASE STATS
    # ========================================================

    def get_stats(self):

        return self.collection.count()