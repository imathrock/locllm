#!/bin/bash

echo "Installing Graph RAG Local AI Assistant..."

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "Python 3 is required. Please install Python 3.8 or higher."
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Install spaCy model
echo "Installing spaCy English model..."
python -m spacy download en_core_web_sm

# Check system dependencies
echo "Checking system dependencies..."

# Check Tesseract
if ! command -v tesseract &> /dev/null; then
    echo "Warning: Tesseract OCR not found."
    echo "Install instructions:"
    echo "  Ubuntu/Debian: sudo apt-get install tesseract-ocr"
    echo "  macOS: brew install tesseract"
    echo "  Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki"
fi

# Check Ollama
if ! command -v ollama &> /dev/null; then
    echo "Warning: Ollama not found."
    echo "Install from: https://ollama.ai"
    echo "Then run: ollama pull llama3.2"
fi

echo ""
echo "Installation complete!"
echo ""
echo "To get started:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Initialize: python main.py --init"
echo "3. Add document: python main.py --add-doc test_document.txt"
echo "4. Query: python main.py --query 'What products does Apple make?'"
echo "5. Interactive mode: python main.py --interactive"