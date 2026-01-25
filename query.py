from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
import chromadb
from pathlib import Path

print("Loading models (this may take 10-15 seconds)...")

# Load LLM (4GB model)
llm = Llama(
    model_path="mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    n_ctx=5000,          # Context window
    n_gpu_layers=35,      # CPU only (set to 35+ for GPU)
    verbose=False        # Suppress llama.cpp logs
)

# Load embedding model (must match ingestion)
emb = SentenceTransformer('all-MiniLM-L6-v2')

# Connect to vector database
try:
    col = chromadb.PersistentClient("./chroma_db").get_collection("docs")
    print(f"Connected to database ({col.count()} chunks available)")
except Exception as e:
    print(f"Error: Could not connect to database. Did you run ingest.py first?")
    print(f"Details: {e}")
    exit(1)

print("\n=== Local RAG Assistant ===")
print("Type your questions below. Commands: 'quit', 'stats', 'clear'\n")

conversation_history = []

while True:
    # Get user input
    try:
        q = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
        break
    
    if not q:
        continue
    
    # Handle commands
    if q.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break
    
    if q.lower() == 'stats':
        print(f"\nDatabase stats:")
        print(f"  Total chunks: {col.count()}")
        print(f"  Questions asked: {len(conversation_history)}")
        continue
    
    if q.lower() == 'clear':
        conversation_history = []
        print("Conversation history cleared.\n")
        continue
    
    # Retrieve relevant context
    try:
        results = col.query(
            query_embeddings=[emb.encode(q).tolist()],
            n_results=3
        )
    except Exception as e:
        print(f"Search error: {e}\n")
        continue
    
    # Check if any results found
    if not results['documents'][0]:
        print("No relevant information found in database.\n")
        continue
    
    # Combine retrieved chunks
    ctx = '\n\n'.join(results['documents'][0])
    
    # Show sources (optional - comment out if too verbose)
    sources = set(meta['source'] for meta in results['metadatas'][0])
    print(f"[Searching: {', '.join(Path(s).name for s in sources)}]")
    
    # Build prompt
    prompt = f"[INST]Answer based only on this context:\n{ctx}\n\nQuestion: {q}[/INST]"
    
    # Generate response
    try:
        response = llm(
            prompt,
            max_tokens=256,
            stop=["[/INST]", "\n\n"],
            temperature=0.7,     # Lower = more focused, higher = more creative
            top_p=0.9
        )
        
        answer = response['choices'][0]['text'].strip()
        
        # Display answer
        print(f"\n{answer}\n")
        
        # Save to history
        conversation_history.append({"question": q, "answer": answer})
        
    except Exception as e:
        print(f"Generation error: {e}\n")