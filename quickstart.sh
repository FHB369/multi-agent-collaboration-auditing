#!/bin/bash

# Quick start script for Multi-Agent SWE-bench Solver

echo "=========================================="
echo "Multi-Agent SWE-bench Solver - Quick Start"
echo "=========================================="
echo ""

# Check if .env exists
if [ ! -f .env ]; then
    echo "⚠️  No .env file found. Creating from template..."
    cp .env.example .env
    echo "✓ Created .env file"
    echo ""
    echo "Please edit .env with your Azure OpenAI credentials:"
    echo "  - AZURE_OPENAI_ENDPOINT"
    echo "  - AZURE_OPENAI_API_KEY"
    echo "  - AZURE_OPENAI_DEPLOYMENT_NAME"
    echo ""
    echo "Then run this script again."
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt
echo "✓ Dependencies installed"
echo ""

# Run with sample task
echo "=========================================="
echo "Running with sample task..."
echo "=========================================="
echo ""
python main.py --sample

echo ""
echo "=========================================="
echo "Quick start complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Check the output/ directory for results"
echo "  2. Run auditor: python auditor.py --logs output/collaboration_logs_*.json"
echo "  3. Download SWE-bench: python data_loader.py"
echo "  4. Run with real data: python main.py --input data/swe_bench_lite.jsonl --limit 5"
echo ""
