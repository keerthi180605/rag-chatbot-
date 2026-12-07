import os
import re
from uuid import uuid4

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from fastembed import TextEmbedding
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv(override=True)

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("Qdrant environment variables are missing.")

COLLECTION_NAME = "company_documents"
from qdrant_client.models import PayloadSchemaType
# ==========================================
# EMBEDDING MODEL
# ==========================================

class EmbeddingModel:
    def __init__(self):
        self.model = TextEmbedding(
            model_name="BAAI/bge-small-en-v1.5"
        )

    def encode(self, texts, normalize_embeddings=False):
        single_input = isinstance(texts, str)

        if single_input:
            texts = [texts]

        embeddings = np.array(
            list(self.model.embed(texts))
        )

        if normalize_embeddings:
            norms = np.linalg.norm(
                embeddings, axis=1, keepdims=True
            )
            embeddings = embeddings / np.maximum(norms, 1e-12)

        return embeddings[0] if single_input else embeddings


model = EmbeddingModel()


# ==========================================
# QDRANT CONNECTION
# ==========================================

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=30
)
from qdrant_client.models import VectorParams, Distance

from qdrant_client.models import PayloadSchemaType

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="chunking_method",
    field_schema=PayloadSchemaType.KEYWORD,
    wait=True
)


# ==========================================
# LOAD DOCUMENT
# ==========================================

def load_document():

    with open(
        "documents/sample.txt",
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()


# ==========================================
# 1. FIXED-SIZE CHUNKING
# ==========================================

def create_fixed_chunks(text):

    chunk_size = 500
    overlap = 50

    chunks = []

    for i in range(0, len(text), chunk_size - overlap):

        chunk = text[i:i + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# ==========================================
# 2. SENTENCE-BASED CHUNKING
# ==========================================

def create_chunks(text):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    chunks = []
    current_chunk = ""

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        if not current_chunk:
            current_chunk = sentence

        elif len(current_chunk) + len(sentence) + 1 <= 500:
            current_chunk += " " + sentence

        else:
            chunks.append(current_chunk)
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ==========================================
# 3. RECURSIVE CHARACTER CHUNKING
# ==========================================

def create_recursive_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    return splitter.split_text(text)


# ==========================================
# 4. SEMANTIC CHUNKING
# ==========================================

def create_semantic_chunks(text):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    if not sentences:
        return []

    embeddings = model.encode(
        sentences,
        normalize_embeddings=True
    )

    chunks = []
    current_chunk = sentences[0]

    for i in range(1, len(sentences)):

        similarity = float(
            embeddings[i - 1] @ embeddings[i]
        )

        if (
            similarity >= 0.65
            and len(current_chunk) + len(sentences[i]) + 1 <= 500
        ):

            current_chunk += " " + sentences[i]

        else:

            chunks.append(current_chunk)
            current_chunk = sentences[i]

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ==========================================
# CHUNKING COMPARISON
# ==========================================

CHUNKING_METHODS = {
    "fixed": create_fixed_chunks,
    "sentence": create_chunks,
    "recursive": create_recursive_chunks,
    "semantic": create_semantic_chunks
}


def compare_chunking_methods(text):

    print("\n========== CHUNKING COMPARISON ==========")

    for name, method in CHUNKING_METHODS.items():

        chunks = method(text)

        average_length = (
            sum(len(chunk) for chunk in chunks) / len(chunks)
            if chunks else 0
        )

        print(f"\nMethod: {name}")
        print(f"Number of chunks: {len(chunks)}")
        print(f"Average length: {average_length:.2f}")

        if chunks:
            print("First chunk:", chunks[0])

    print("\n=========================================")


# ==========================================
# ADD DOCUMENTS TO QDRANT
# ==========================================

def add_documents(
    text,
    filename="sample.txt",
    chunking_method="sentence"
):

    if chunking_method not in CHUNKING_METHODS:
        raise ValueError("Invalid chunking method.")

    chunks = CHUNKING_METHODS[chunking_method](text)

    if not chunks:
        print("No chunks available.")
        return

    embeddings = model.encode(chunks).tolist()

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        points.append({
            "id": str(uuid4()),
            "vector": embedding,
            "payload": {
                "text": chunk,
                "filename": filename,
                "chunking_method": chunking_method
            }
        })

    response = client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    print(f"\n{chunking_method} chunks uploaded successfully!")
    print("Number of chunks:", len(chunks))
    print("Qdrant status:", response.status)


# ==========================================
# SEARCH DOCUMENTS
# ==========================================

def search_documents(question, chunking_method=None):

    question_embedding = model.encode(
        [question]
    )[0].tolist()

    query_filter = None

    if chunking_method:

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        query_filter = Filter(
            must=[
                FieldCondition(
                    key="chunking_method",
                    match=MatchValue(value=chunking_method)
                )
            ]
        )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_embedding,
        query_filter=query_filter,
        limit=3,
        with_payload=True
    )

    documents = []

    for point in results.points:

        documents.append({
            "text": point.payload.get("text", ""),
            "filename": point.payload.get("filename", ""),
            "chunking_method": point.payload.get("chunking_method", "unknown"),
            "score": point.score
        })

    return documents


# ==========================================
# COMPARE RETRIEVAL RESULTS
# ==========================================

def compare_retrieval_methods(text, question):

    print("\n========== RETRIEVAL COMPARISON ==========")

    for method in CHUNKING_METHODS:

        print(f"\nTesting method: {method}")

        # Upload chunks for this method
        add_documents(
            text,
            "sample.txt",
            method
        )

        # Retrieve only chunks belonging to this method
        results = search_documents(
            question,
            chunking_method=method
        )

        for result in results:

            print("\nRetrieved text:")
            print(result["text"])

            print("Similarity score:", round(result["score"], 4))

    print("\n==========================================")


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    text = load_document()

    question = "What technologies does the company use?"

    # Compare chunking statistics
    compare_chunking_methods(text)

    # Compare retrieval using all four methods
    compare_retrieval_methods(text, question)
