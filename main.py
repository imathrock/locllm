#!/usr/bin/env python3
"""
Graph RAG Local AI Assistant
"""

import click
import os
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Add src to path
sys.path.insert(0, 'src')

from config import Config
from graph_rag_assistant import GraphRAGAssistant

console = Console()

@click.command()
@click.option('--init', is_flag=True, help='Initialize the assistant')
@click.option('--add-doc', type=str, help='Add a document to the knowledge graph')
@click.option('--query', type=str, help='Ask a question using graph RAG')
@click.option('--interactive', is_flag=True, help='Start interactive mode')
@click.option('--show-graph', is_flag=True, help='Show graph statistics')
@click.option('--visualize', is_flag=True, help='Create graph visualization')
def main(init, add_doc, query, interactive, show_graph, visualize):
    """Graph RAG Local AI Assistant"""
    
    config = Config()
    
    if init:
        initialize_assistant(config)
        return
    
    if not config.is_initialized():
        console.print("[red]Assistant not initialized. Run with --init first.[/red]")
        return
    
    assistant = GraphRAGAssistant(config)
    
    if add_doc:
        add_document(assistant, add_doc)
    elif query:
        answer_query(assistant, query)
    elif show_graph:
        show_graph_stats(assistant)
    elif visualize:
        visualize_graph(assistant)
    elif interactive:
        interactive_mode(assistant)
    else:
        console.print("Use --help for available options")

def initialize_assistant(config):
    """Initialize the Graph RAG assistant"""
    console.print("[blue]Initializing Graph RAG Assistant...[/blue]")
    
    try:
        config.create_directories()
        console.print("[green]✓ Created data directories[/green]")
        
        # Test dependencies
        try:
            import spacy
            import networkx
            import ollama
            console.print("[green]✓ Core dependencies available[/green]")
        except ImportError as e:
            console.print(f"[yellow]⚠ Missing dependency: {e}[/yellow]")
        
        # Test Ollama
        try:
            ollama.list()
            console.print("[green]✓ Ollama connection successful[/green]")
        except:
            console.print("[yellow]⚠ Ollama not available[/yellow]")
        
        console.print("[green]✓ Graph RAG Assistant initialized![/green]")
        console.print("\n[blue]Next steps:[/blue]")
        console.print("1. Install spaCy model: python -m spacy download en_core_web_sm")
        console.print("2. Install Ollama and pull model: ollama pull llama3.2")
        console.print("3. Add documents: python main.py --add-doc document.pdf")
        
    except Exception as e:
        console.print(f"[red]Initialization failed: {e}[/red]")

def add_document(assistant, doc_path):
    """Add document and build knowledge graph"""
    console.print(f"[blue]Processing document: {doc_path}[/blue]")
    
    try:
        with console.status("[blue]Extracting entities and relationships...[/blue]"):
            result = assistant.add_document(doc_path)
        
        if result:
            console.print(f"[green]✓ Document processed successfully[/green]")
            
            table = Table(title="Graph Statistics")
            table.add_column("Metric", style="cyan")
            table.add_column("Count", style="green")
            
            table.add_row("Entities Added", str(result.get('entities', 0)))
            table.add_row("Relationships Added", str(result.get('relationships', 0)))
            table.add_row("Text Chunks", str(result.get('chunks', 0)))
            table.add_row("Total Graph Nodes", str(result.get('total_nodes', 0)))
            table.add_row("Total Graph Edges", str(result.get('total_edges', 0)))
            
            console.print(table)
        else:
            console.print("[red]Failed to process document[/red]")
            
    except Exception as e:
        console.print(f"[red]Error processing document: {e}[/red]")

def answer_query(assistant, query):
    """Answer query using Graph RAG"""
    console.print(Panel(f"[bold]Question:[/bold] {query}", title="Graph RAG Query"))
    
    try:
        with console.status("[blue]Searching knowledge graph...[/blue]"):
            response = assistant.query(query)
        
        console.print(Panel(response['answer'], title="Answer", border_style="green"))
        
        if response.get('entities'):
            console.print(f"\n[dim]Related entities: {', '.join(response['entities'][:5])}[/dim]")
        
        if response.get('reasoning'):
            console.print(f"[dim]Graph reasoning: {response['reasoning']}[/dim]")
            
    except Exception as e:
        console.print(f"[red]Error processing query: {e}[/red]")

def show_graph_stats(assistant):
    """Show knowledge graph statistics"""
    try:
        stats = assistant.get_graph_stats()
        
        table = Table(title="Knowledge Graph Statistics")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        for key, value in stats.items():
            table.add_row(key.replace('_', ' ').title(), str(value))
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[red]Error getting graph stats: {e}[/red]")

def visualize_graph(assistant):
    """Create graph visualization"""
    try:
        with console.status("[blue]Creating graph visualization...[/blue]"):
            viz_path = assistant.visualize_graph()
        
        if viz_path:
            console.print(f"[green]✓ Graph visualization saved to: {viz_path}[/green]")
        else:
            console.print("[yellow]No graph data to visualize[/yellow]")
            
    except Exception as e:
        console.print(f"[red]Error creating visualization: {e}[/red]")

def interactive_mode(assistant):
    """Interactive Graph RAG mode"""
    console.print(Panel("Welcome to Graph RAG Interactive Mode", title="Graph RAG Assistant"))
    console.print("[dim]Commands: 'stats' for graph info, 'viz' to visualize, 'quit' to exit[/dim]\n")
    
    while True:
        try:
            query = console.input("[bold blue]You:[/bold blue] ")
            
            if query.lower() in ['quit', 'exit', 'q']:
                console.print("[blue]Goodbye![/blue]")
                break
            elif query.lower() == 'stats':
                show_graph_stats(assistant)
                continue
            elif query.lower() == 'viz':
                visualize_graph(assistant)
                continue
            
            if not query.strip():
                continue
            
            with console.status("[blue]Searching knowledge graph...[/blue]"):
                response = assistant.query(query)
            
            console.print(f"[bold green]Assistant:[/bold green] {response['answer']}")
            
            if response.get('entities'):
                console.print(f"[dim]Related: {', '.join(response['entities'][:3])}[/dim]")
            
            console.print()
            
        except KeyboardInterrupt:
            console.print("\n[blue]Goodbye![/blue]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]\n")

if __name__ == '__main__':
    main()