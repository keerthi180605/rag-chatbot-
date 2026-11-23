import os
from uuid import uuid4

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to Qdrant Cloud
client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

COLLECTION_NAME = "company_documents"


def load_document():
    with open("documents/sample.txt", "r", encoding="utf-8") as file:
        return file.read()


def create_chunks(text):
    sentences = text.replace("\n", " ").split(". ")

    chunks = []
    current_chunk = ""

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        if len(current_chunk) + len(sentence) <= 500:
            current_chunk += sentence + " "

        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + "  "

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks

def add_documents(text, filename="sample.txt"):
    chunks = create_chunks(text)
    
    embeddings = model.encode(chunks).tolist()

    points = []

    for chunk, embedding in zip(chunks, embeddings):
        points.append({
            "id": str(uuid4()),
            "vector": embedding,
            "payload": {
                "text": chunk,
                "filename": filename
            }
        })

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print("Documents added successfully!")
    print("Number of chunks:", len(chunks))


def search_documents(question):
    question_embedding = model.encode([question])[0].tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_embedding,
        limit=2
    )

    documents = []

    for point in results.points:
        documents.append(point.payload["text"])

    return documents


if __name__ == "__main__":

    text = load_document()

    add_documents(
        text,
        "sample.txt"
    )

    question = "What technologies does the company use?"

    results = search_documents(question)

    print("\nQuestion:")
    print(question)

    print("\nRelevant information:")

    for result in results:
        print("\n----------------")
        print(result)