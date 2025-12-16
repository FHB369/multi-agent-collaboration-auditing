# Multi-Agent SWE-bench Solver

A collaborative multi-agent system for solving SWE-bench tasks using Azure OpenAI. The system features 5 specialized agents that work together to analyze, plan, implement, review, and integrate solutions to software engineering problems.

## System Architecture

### 5 Specialized Agents

1. **Analyzer Agent**: Analyzes problems and identifies requirements
   - Breaks down complex issues
   - Identifies constraints and requirements
   - Highlights edge cases

2. **Planner Agent**: Creates detailed solution plans
   - Designs solution strategies
   - Identifies files to modify
   - Plans testing approach

3. **Coder Agent**: Implements solutions
   - Generates code changes
   - Follows the plan
   - Documents implementation

4. **Reviewer Agent**: Reviews implementations
   - Checks correctness
   - Identifies bugs
   - Suggests improvements

5. **Integrator Agent**: Synthesizes final solution
   - Combines all inputs
   - Makes final decisions
   - Creates complete patch

### Key Features

- **One LLM Call Per Agent Per Iteration**: Each agent is limited to a single LLM call per iteration
- **Sequential Collaboration**: Agents work in sequence, building on each other's outputs
- **Comprehensive Logging**: All agent interactions are logged for auditing
- **Azure OpenAI Integration**: Uses Azure OpenAI's GPT models

## Setup

### Prerequisites

- Python 3.8+
- Azure OpenAI account with deployed model (gpt-5-mini or similar)
- API keys and endpoint

### Installation

1. Clone or download this project

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
```bash
cp .env.example .env
```

Edit `.env` with your Azure OpenAI credentials:
```
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-5-mini
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

## Usage

### Running with Sample Task

Test the system with a built-in sample task:

```bash
python main.py --sample
```

### Running with SWE-bench Dataset

1. Download SWE-bench Lite dataset:
```bash
python data_loader.py
```

2. Run with the dataset:
```bash
python main.py --input data/swe_bench_lite.jsonl --limit 5
```

### Running with Custom Tasks

Create a JSON or JSONL file with your tasks:

```json
{
  "instance_id": "task_001",
  "problem_statement": "Your problem description here...",
  "hints_text": "Optional hints",
  "repo": "your-repo",
  "base_commit": "commit-hash"
}
```

Run with custom tasks:
```bash
python main.py --input your_tasks.jsonl
```

### Command Line Options

```bash
python main.py [OPTIONS]

Options:
  --input PATH           Path to SWE-bench task file (JSON or JSONL)
  --output-dir PATH      Directory to save outputs (default: output)
  --limit N             Maximum number of tasks to process
  --max-iterations N    Maximum collaboration iterations (default: 5)
  --sample              Run with a sample task for testing
```

## Output Files

The system generates three types of output files:

1. **Collaboration Logs (JSON)**: Complete logs of all agent interactions
   - `output/collaboration_logs_TIMESTAMP.json`

2. **Collaboration Logs (JSONL)**: One task per line for easier processing
   - `output/collaboration_logs_TIMESTAMP.jsonl`

3. **Statistics**: Summary statistics
   - `output/statistics_TIMESTAMP.json`

### Output Format

Each task log includes:
- Task information
- Iteration-by-iteration agent outputs
- Agent reasoning and decisions
- LLM call counts
- Final solution

```json
{
  "task_id": "task_001",
  "task_data": {...},
  "solution": {...},
  "collaboration_logs": [
    {
      "iteration": 1,
      "agent_outputs": {
        "Analyzer": {...},
        "Planner": {...},
        "Coder": {...},
        "Reviewer": {...},
        "Integrator": {...}
      }
    }
  ],
  "total_iterations": 1,
  "agent_statistics": {...}
}
```

## Auditing System

Analyze collaboration logs to understand agent behavior:

```bash
python auditor.py --logs output/collaboration_logs_TIMESTAMP.json
```

The auditor provides:
- Agent contribution analysis
- Collaboration pattern analysis
- Solution quality metrics
- LLM usage statistics

### Generate Audit Report

```bash
python auditor.py \
  --logs output/collaboration_logs_TIMESTAMP.json \
  --output output/audit_report.json
```

## Project Structure

```
swe-bench-multiagent/
├── base_agent.py          # Base agent class with Azure OpenAI integration
├── agents.py              # 5 specialized agent implementations
├── orchestrator.py        # Multi-agent collaboration orchestrator
├── main.py               # Main entry point
├── data_loader.py        # SWE-bench dataset loader
├── auditor.py            # Auditing and analysis tools
├── requirements.txt      # Python dependencies
├── .env.example         # Environment variable template
└── README.md            # This file
```

## Agent Collaboration Flow

```
Task Input
    ↓
[Analyzer] → Analyzes problem, identifies requirements
    ↓
[Planner] → Creates solution plan
    ↓
[Coder] → Implements solution
    ↓
[Reviewer] → Reviews implementation
    ↓
[Integrator] → Synthesizes final solution
    ↓
Final Output + Logs
```

## Example: Sample Task Run

```bash
python main.py --sample
```

Output:
```
================================================================================
Starting multi-agent collaboration for task: sample_task_001
================================================================================

--- Iteration 1 ---

[Analyzer] Processing...
[Analyzer] Complete - LLM calls: 1
[Planner] Processing...
[Planner] Complete - LLM calls: 1
[Coder] Processing...
[Coder] Complete - LLM calls: 1
[Reviewer] Processing...
[Reviewer] Complete - LLM calls: 1
[Integrator] Processing...
[Integrator] Complete - LLM calls: 1

================================================================================
Task sample_task_001 completed!
================================================================================

SUMMARY
================================================================================
Total tasks processed: 1
Total LLM calls: 5
Average LLM calls per task: 5.00
```

## Advanced Usage

### Custom Agent Configuration

Modify agents in `agents.py` to change:
- System prompts
- Temperature settings
- Output format
- Processing logic

### Extending the System

Add new agents by:
1. Creating a new agent class inheriting from `BaseAgent`
2. Implementing the `process()` method
3. Adding to the orchestrator's agent list

### Batch Processing

Process multiple task files:
```bash
for file in data/*.jsonl; do
  python main.py --input "$file" --output-dir "output/$(basename $file .jsonl)"
done
```

## Performance Considerations

- Each agent makes exactly 1 LLM call per iteration
- Total LLM calls = 5 per task (1 per agent)
- Adjust `max_tokens` in agent implementations for longer outputs
- Use `--limit` to control batch size

## Troubleshooting

### "Missing environment variables"
- Ensure `.env` file exists and contains all required variables
- Check that variables are properly formatted (no extra quotes)

### "Failed to get LLM response"
- Verify Azure OpenAI endpoint and API key
- Check deployment name matches your Azure configuration
- Ensure API version is compatible

### "Rate limit exceeded"
- Azure OpenAI has rate limits; add delays between tasks if needed
- Consider using multiple deployments for higher throughput

## Citation

If you use this system in your research, please cite SWE-bench:

```bibtex
@inproceedings{jimenez2024swebench,
  title={SWE-bench: Can Language Models Resolve Real-world Github Issues?},
  author={Jimenez, Carlos E and Yang, John and Wettig, Alexander and Yao, Shunyu and Pei, Kexin and Press, Ofir and Narasimhan, Karthik},
  booktitle={ICLR},
  year={2024}
}
```

## License

This project is provided as-is for research and educational purposes.

## Contributing

Contributions are welcome! Areas for improvement:
- Additional specialized agents
- Multi-iteration refinement loops
- Tool use integration (code execution, testing)
- Better error handling
- Performance optimizations

## Contact

For questions or issues, please open an issue in the repository.
