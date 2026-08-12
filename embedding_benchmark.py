import time
from sentence_transformers import SentenceTransformer


EMBEDDING_MODELS = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "BGE-small-en-v1.5": "BAAI/bge-small-en-v1.5",
}


TEST_TEXTS = [
    "What is normalization in DBMS?",
    "What are the different types of operating systems?",
    "What are the features of Python?",
    "What is React and how does it work?",
    "Explain database management systems.",
    "What is a process in an operating system?",
    "Explain Python functions and classes.",
    "What are React components?",
]


NUM_RUNS = 5


def benchmark_embeddings():

    results = []

    for name, model_name in EMBEDDING_MODELS.items():

        print("\n" + "=" * 60)
        print(f"Testing Embedding Model: {name}")
        print("=" * 60)

        # --------------------------------------------------
        # MODEL LOAD
        # --------------------------------------------------

        start = time.perf_counter()

        model = SentenceTransformer(model_name)

        load_time = time.perf_counter() - start

        # --------------------------------------------------
        # WARMUP
        # --------------------------------------------------

        model.encode(
            ["Warmup sentence for embedding model."],
            normalize_embeddings=True
        )

        # --------------------------------------------------
        # BENCHMARK
        # --------------------------------------------------

        run_times = []

        for i in range(NUM_RUNS):

            start = time.perf_counter()

            embeddings = model.encode(
                TEST_TEXTS,
                normalize_embeddings=True
            )

            elapsed = time.perf_counter() - start

            run_times.append(elapsed)

            print(
                f"Run {i + 1}: "
                f"{elapsed:.4f} seconds"
            )

        # --------------------------------------------------
        # RESULTS
        # --------------------------------------------------

        average_encoding_time = sum(run_times) / len(run_times)

        dimension = embeddings.shape[1]

        result = {
            "model": name,
            "model_id": model_name,
            "load_time": round(load_time, 3),
            "average_encoding_time": round(
                average_encoding_time,
                4
            ),
            "dimension": dimension,
        }

        results.append(result)

        print("\nResult:")
        print(result)

    # ------------------------------------------------------
    # FASTEST MODEL
    # ------------------------------------------------------

    fastest = min(
        results,
        key=lambda x: x["average_encoding_time"]
    )

    print("\n")
    print("=" * 60)
    print("FASTEST EMBEDDING MODEL")
    print("=" * 60)

    print(f"Model      : {fastest['model']}")
    print(
        f"Encoding   : "
        f"{fastest['average_encoding_time']} seconds"
    )
    print(f"Dimension  : {fastest['dimension']}")

    print("=" * 60)

    return results


if __name__ == "__main__":
    benchmark_embeddings()