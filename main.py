"""
Main entry point for the multi-agent SWE-bench solver.
Loads tasks, runs the multi-agent system, and generates auditing datasets.
"""

import os
import json
import argparse
from datetime import datetime
from typing import List, Dict, Any
from dotenv import load_dotenv
from orchestrator import MultiAgentOrchestrator

load_dotenv()


def load_swe_bench_tasks(input_path: str, limit: int = None) -> List[Dict[str, Any]]:
    """
    Load SWE-bench tasks from a JSON or JSONL file.
    
    Args:
        input_path: Path to the task file
        limit: Maximum number of tasks to load
        
    Returns:
        List of task dictionaries
    """
    tasks = []
    
    if input_path.endswith('.jsonl'):
        with open(input_path, 'r') as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                tasks.append(json.loads(line))
    else:
        with open(input_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, list):
                tasks = data[:limit] if limit else data
            else:
                tasks = [data]
    
    print(f"Loaded {len(tasks)} tasks from {input_path}")
    return tasks


def create_sample_task() -> Dict[str, Any]:
    """
    Create a sample SWE-bench-like task for testing.
    
    Returns:
        Sample task dictionary
    """
    return {
        "instance_id": "sample_task_001",
        "problem_statement": """There is a bug in the `calculate_discount` function in the `pricing.py` module. 
When a user applies a discount code, the function incorrectly calculates the final price 
if the discount percentage is greater than 50%. The function should cap the discount at 50% 
but currently allows discounts up to 100%, resulting in negative prices.

The issue is in the validation logic that checks the discount percentage before applying it.

Expected behavior:
- Discounts should be capped at 50%
- Any discount code with > 50% should be treated as 50%
- Final price should never be negative

Current buggy behavior:
- Discounts > 50% are applied as-is
- This can result in negative prices
""",
        "hints_text": "Check the discount validation in the apply_discount method. The comparison operator might be incorrect.",
        "created_at": datetime.utcnow().isoformat(),
        "repo": "sample-ecommerce-repo",
        "base_commit": "abc123def456",
        "patch": "",  # Empty for now
        "test_patch": "",  # Empty for now
        "version": "1.0",
        "FAIL_TO_PASS": '["test_discount_over_50_percent", "test_negative_price_prevention"]',
        "PASS_TO_PASS": '["test_normal_discount", "test_zero_discount", "test_exact_50_percent"]'
    }


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent SWE-bench Solver with Collaboration Logging"
    )
    parser.add_argument(
        '--input',
        type=str,
        default=None,
        help='Path to SWE-bench task file (JSON or JSONL)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Directory to save output files'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Maximum number of tasks to process'
    )
    parser.add_argument(
        '--max-iterations',
        type=int,
        default=5,
        help='Maximum collaboration iterations per task'
    )
    parser.add_argument(
        '--sample',
        action='store_true',
        help='Run with a sample task for testing'
    )
    
    args = parser.parse_args()
    
    # Verify Azure OpenAI configuration
    required_env_vars = [
        'AZURE_OPENAI_ENDPOINT',
        'AZURE_OPENAI_API_KEY',
        'AZURE_OPENAI_DEPLOYMENT_NAME'
    ]
    
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    if missing_vars:
        print(f"Error: Missing required environment variables: {', '.join(missing_vars)}")
        print("Please set them in your .env file")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load tasks
    if args.sample:
        print("Running with sample task...")
        tasks = [create_sample_task()]
    elif args.input:
        tasks = load_swe_bench_tasks(args.input, args.limit)
    else:
        print("No input file provided. Running with sample task...")
        tasks = [create_sample_task()]
    
    # Initialize orchestrator
    orchestrator = MultiAgentOrchestrator(max_iterations=args.max_iterations)
    
    # Process each task
    for i, task in enumerate(tasks, 1):
        print(f"\n{'#'*80}")
        print(f"Processing Task {i}/{len(tasks)}")
        print(f"{'#'*80}")
        
        try:
            result = orchestrator.solve_task(task)
            print(f"✓ Task {task.get('instance_id', 'unknown')} completed successfully")
        except Exception as e:
            print(f"✗ Error processing task {task.get('instance_id', 'unknown')}: {str(e)}")
            continue
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save as JSON
    json_output_path = os.path.join(args.output_dir, f"collaboration_logs_{timestamp}.json")
    orchestrator.save_logs(json_output_path)
    
    # Save as JSONL for easier processing
    jsonl_output_path = os.path.join(args.output_dir, f"collaboration_logs_{timestamp}.jsonl")
    orchestrator.save_logs_jsonl(jsonl_output_path)
    
    # Save summary statistics
    stats = orchestrator.get_summary_statistics()
    stats_output_path = os.path.join(args.output_dir, f"statistics_{timestamp}.json")
    with open(stats_output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Total tasks processed: {stats['total_tasks_processed']}")
    print(f"Total LLM calls: {stats['total_llm_calls']}")
    print(f"Average LLM calls per task: {stats['average_llm_calls_per_task']:.2f}")
    print(f"\nOutputs saved to:")
    print(f"  - {json_output_path}")
    print(f"  - {jsonl_output_path}")
    print(f"  - {stats_output_path}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
