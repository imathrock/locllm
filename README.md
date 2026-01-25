# Local Graph RAG AI Assistant
**Very very rudimentary and incomplete, this system had been vibe coded.** 


A local-first AI assistant using Graph RAG (Retrieval Augmented Generation) that builds knowledge graphs from your documents for enhanced understanding and retrieval.

## Features

- **Graph RAG**: Creates knowledge graphs from documents
- **Entity & Relationship Extraction**: Identifies entities and their relationships
- **Local Operation**: 100% local, no external APIs
- **Multi-format Support**: PDFs, text files, images (OCR)
- **Graph-based Retrieval**: Finds related information through graph traversal
- **Community Detection**: Groups related concepts automatically

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Initialize
python main.py --init

# Add documents and build graph
python main.py --add-doc document.pdf

# Query using graph traversal
python main.py --query "What are the relationships between X and Y?"

# Interactive mode
python main.py --interactive
```

## Architecture

- **Graph Database**: NetworkX for local graph storage
- **Entity Extraction**: spaCy NLP for entity recognition
- **Embeddings**: sentence-transformers for semantic similarity
- **LLM**: Ollama for local language processing
- **OCR**: Tesseract for image text extraction