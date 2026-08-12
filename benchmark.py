import time
import ollama
from sentence_transformers import SentenceTransformer


# ============================================================
# MODELS
# ============================================================

EMBEDDING_MODELS = {
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
    "BGE Small": "BAAI/bge-small-en-v1.5",
}

LLM_MODELS = [
    "llama3.2:3b",
    "llama3.1:latest",
]


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

def load_embedding_model(model_name):
    """
    Load a sentence-transformer embedding model.
    """

    print(f"Loading embedding model: {model_name}")

    start = time.perf_counter()

    model = SentenceTransformer(model_name)

    load_time = time.perf_counter() - start

    print(f"Embedding model loaded in {load_time:.3f}s")

    return model, load_time


# ============================================================
# EMBEDDING BENCHMARK
# ============================================================

def benchmark_embedding(model_name, texts):
    """
    Measures the time required to generate embeddings.
    """

    model, load_time = load_embedding_model(model_name)

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embedding_time = time.perf_counter() - start

    return {
        "embedding_model": model_name,
        "model_load_time": round(load_time, 4),
        "embedding_time": round(embedding_time, 4),
        "embedding_dimension": embeddings.shape[1],
        "embeddings": embeddings,
        "model": model,
    }


# ============================================================
# LLM BENCHMARK
# ============================================================

def benchmark_llm(model_name, context, question):
    """
    Measures Ollama reasoning/generation time.
    """

    prompt = f"""
You are a question-answering assistant.

Answer the question ONLY using the provided context.

If the context does not contain enough information to answer
the question, say:

"I couldn't find this information in the provided documents."

Do not use outside knowledge.
Do not guess.

CONTEXT:
--------------------
{context}
--------------------

QUESTION:
{question}

ANSWER:
"""

    start = time.perf_counter()

    response = ollama.chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    llm_time = time.perf_counter() - start

    answer = response["message"]["content"].strip()

    return {
        "llm": model_name,
        "llm_time": round(llm_time, 4),
        "answer": answer,
    }


# ============================================================
# FULL CONFIGURATION BENCHMARK
# ============================================================

def run_llm_comparison(context, question):
    """
    Compare all reasoning LLMs using the same context/question.
    """

    results = []

    for llm in LLM_MODELS:

        print(f"\nTesting LLM: {llm}")

        result = benchmark_llm(
            model_name=llm,
            context=context,
            question=question
        )

        results.append(result)

    return results