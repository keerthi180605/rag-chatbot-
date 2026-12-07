# RAG AI Chatbot

An AI-powered chatbot that allows users to upload documents and ask questions about their content. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate contextual answers using an LLM.

## Live Demo

**Frontend:** https://rag-chatbot-tau-bice.vercel.app/

**Backend API:** https://rag-chatbot-yb7j.onrender.com

**API Documentation:** https://rag-chatbot-yb7j.onrender.com/docs

## Project Overview

This project implements a document-based question-answering system using Retrieval-Augmented Generation.

Users can upload PDF and TXT documents and ask questions related to their content. The application retrieves relevant document chunks from a vector database and uses the Groq LLM to generate answers based on the retrieved context.

## Features

- Upload PDF and TXT documents.
- Ask questions about uploaded documents.
- Generate context-aware answers using RAG.
- Store and retrieve document embeddings using Qdrant Cloud.
- Display relevant source information.
- Support multiple text chunking strategies.
- Responsive web-based chatbot interface.

## Technologies Used

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| LLM | Groq API |
| Embeddings | FastEmbed |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Vector Database | Qdrant Cloud |
| Document Processing | PyPDF |
| Deployment | Render, Vercel |
| Version Control | Git, GitHub |

## System Architecture

1. **Document Upload:** Users upload PDF or TXT documents through the frontend.
2. **Text Extraction:** The backend extracts text from uploaded documents.
3. **Text Chunking:** Extracted text is divided into smaller chunks.
4. **Embedding Generation:** FastEmbed converts text chunks into vector embeddings.
5. **Vector Storage:** Embeddings and document metadata are stored in Qdrant Cloud.
6. **Question Processing:** The user's question is converted into an embedding.
7. **Retrieval:** Qdrant retrieves relevant document chunks.
8. **Answer Generation:** Groq LLM generates an answer using the retrieved context.
9. **Response:** The frontend displays the answer and relevant sources.

## Chunking Methods

The project supports four chunking strategies:

- Fixed-size chunking
- Sentence chunking
- Recursive character chunking
- Semantic chunking

These methods can be compared to understand how different chunking strategies affect document retrieval.

## Project Structure

```text
rag-chatbot/
│
├── main.py
├── rag.py
├── index.html
├── requirements.txt
├── .env
├── documents/
└── venv/
```

Note: The `.env` file contains private credentials and should never be uploaded to GitHub.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/keerthi180605/rag-chatbot-.git
```

### 2. Navigate to the project directory

```bash
cd rag-chatbot-
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file and add your credentials:

```env
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key
```

Use your own credentials. Never commit this file to GitHub.

### 7. Run the backend

```bash
uvicorn main:app --reload
```

The backend will run locally at:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

## Deployment

- **Frontend:** Deployed on Vercel.
- **Backend:** Deployed on Render.
- **Vector Database:** Hosted on Qdrant Cloud.
- **LLM Integration:** Groq API.

## Future Enhancements

- Conversation history and memory.
- Support for additional document formats.
- Improved retrieval accuracy.
- User authentication.
- Advanced document comparison.
- More retrieval evaluation techniques.

## Author

Developed as an AI/ML project focused on Retrieval-Augmented Generation, document processing, vector databases, and LLM integration.
