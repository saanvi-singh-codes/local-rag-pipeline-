# Local RAG Pipeline Assistant
This is an interactive local Retrieval-Augmented Generation (RAG) system built using LangChain, Ollama, and Chroma DB. This pipeline allows you to query any text document locally with complete privacy.

## Tech Stack
- **Framework:** LangChain (`langchain-ollama`, `langchain-chroma`)
- **Embedding Model:** `nomic-embed-text` via Ollama
- **LLM:** `llama3.2` via Ollama
- **Vector Database:** Chroma DB

## Features
- Lots of comments to explain the code
- Dynamic text configuration (chunk size, overlap, retrieval limit).
- Interactive console loop with automatic blank entry filtering and exit commands.
- Factual grounding forcing answers solely from the provided context file.