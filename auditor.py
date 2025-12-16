"""
Auditing and analysis tools for multi-agent collaboration logs.
Analyzes agent interactions, decision patterns, and collaboration effectiveness.
"""

import json
import os
from typing import Dict, Any, List
from collections import defaultdict
from datetime import datetime


class CollaborationAuditor:
    """Analyzes multi-agent collaboration logs for auditing and insights."""
    
    def __init__(self, logs_path: str):
        """
        Initialize auditor with collaboration logs.
        
        Args:
            logs_path: Path to the collaboration logs JSON file
        """
        with open(logs_path, 'r') as f:
            self.logs = json.load(f)
        
        print(f"Loaded {len(self.logs)} task logs for analysis")
    
    def analyze_agent_contributions(self) -> Dict[str, Any]:
        """
        Analyze each agent's contributions and patterns.
        
        Returns:
            Dictionary with agent-wise analysis
        """
        agent_stats = defaultdict(lambda: {
            "total_calls": 0,
            "successful_calls": 0,
            "errors": 0,
            "avg_output_length": []
        })
        
        for task_log in self.logs:
            for iteration in task_log.get("collaboration_logs", []):
                for agent_name, agent_output in iteration.get("agent_outputs", {}).items():
                    agent_stats[agent_name]["total_calls"] += 1
                    
                    if "error" in agent_output:
                        agent_stats[agent_name]["errors"] += 1
                    else:
                        agent_stats[agent_name]["successful_calls"] += 1
                        output_length = len(agent_output.get("output", ""))
                        agent_stats[agent_name]["avg_output_length"].append(output_length)
        
        # Calculate averages
        for agent_name, stats in agent_stats.items():
            if stats["avg_output_length"]:
                avg = sum(stats["avg_output_length"]) / len(stats["avg_output_length"])
                stats["avg_output_length"] = round(avg, 2)
            else:
                stats["avg_output_length"] = 0
        
        return dict(agent_stats)
    
    def analyze_collaboration_patterns(self) -> Dict[str, Any]:
        """
        Analyze how agents collaborate and build on each other's work.
        
        Returns:
            Dictionary with collaboration pattern analysis
        """
        patterns = {
            "agent_sequence": [],
            "information_flow": defaultdict(int),
            "decision_points": []
        }
        
        for task_log in self.logs:
            task_id = task_log.get("task_id")
            
            for iteration in task_log.get("collaboration_logs", []):
                agents_in_iteration = list(iteration.get("agent_outputs", {}).keys())
                patterns["agent_sequence"].append(agents_in_iteration)
                
                # Track information flow between agents
                for i, agent in enumerate(agents_in_iteration[:-1]):
                    next_agent = agents_in_iteration[i + 1]
                    flow_key = f"{agent} → {next_agent}"
                    patterns["information_flow"][flow_key] += 1
        
        patterns["information_flow"] = dict(patterns["information_flow"])
        return patterns
    
    def analyze_solution_quality(self) -> Dict[str, Any]:
        """
        Analyze the quality of final solutions.
        
        Returns:
            Dictionary with solution quality metrics
        """
        quality_metrics = {
            "total_tasks": len(self.logs),
            "solutions_with_confidence": 0,
            "avg_confidence": [],
            "solutions_with_concerns": 0,
            "approval_status_distribution": defaultdict(int)
        }
        
        for task_log in self.logs:
            solution = task_log.get("solution", {})
            
            if "confidence_score" in solution:
                quality_metrics["solutions_with_confidence"] += 1
                quality_metrics["avg_confidence"].append(solution["confidence_score"])
            
            if solution.get("remaining_concerns"):
                quality_metrics["solutions_with_concerns"] += 1
            
            # Check review approval status
            for iteration in task_log.get("collaboration_logs", []):
                reviewer_output = iteration.get("agent_outputs", {}).get("Reviewer", {})
                review = reviewer_output.get("metadata", {}).get("review", {})
                if "approval_status" in review:
                    status = review["approval_status"]
                    quality_metrics["approval_status_distribution"][status] += 1
        
        if quality_metrics["avg_confidence"]:
            avg = sum(quality_metrics["avg_confidence"]) / len(quality_metrics["avg_confidence"])
            quality_metrics["avg_confidence"] = round(avg, 2)
        else:
            quality_metrics["avg_confidence"] = 0
        
        quality_metrics["approval_status_distribution"] = dict(
            quality_metrics["approval_status_distribution"]
        )
        
        return quality_metrics
    
    def analyze_llm_usage(self) -> Dict[str, Any]:
        """
        Analyze LLM call patterns and efficiency.
        
        Returns:
            Dictionary with LLM usage statistics
        """
        llm_stats = {
            "total_tasks": len(self.logs),
            "total_llm_calls": 0,
            "calls_per_task": [],
            "calls_per_agent": defaultdict(int)
        }
        
        for task_log in self.logs:
            task_calls = 0
            
            for iteration in task_log.get("collaboration_logs", []):
                for agent_name, agent_output in iteration.get("agent_outputs", {}).items():
                    calls = agent_output.get("llm_calls_this_iteration", 0)
                    task_calls += calls
                    llm_stats["calls_per_agent"][agent_name] += calls
            
            llm_stats["calls_per_task"].append(task_calls)
            llm_stats["total_llm_calls"] += task_calls
        
        if llm_stats["calls_per_task"]:
            avg = sum(llm_stats["calls_per_task"]) / len(llm_stats["calls_per_task"])
            llm_stats["avg_calls_per_task"] = round(avg, 2)
        else:
            llm_stats["avg_calls_per_task"] = 0
        
        llm_stats["calls_per_agent"] = dict(llm_stats["calls_per_agent"])
        del llm_stats["calls_per_task"]  # Remove raw data
        
        return llm_stats
    
    def generate_audit_report(self, output_path: str):
        """
        Generate a comprehensive audit report.
        
        Args:
            output_path: Path to save the audit report
        """
        report = {
            "audit_timestamp": datetime.utcnow().isoformat(),
            "logs_analyzed": len(self.logs),
            "agent_contributions": self.analyze_agent_contributions(),
            "collaboration_patterns": self.analyze_collaboration_patterns(),
            "solution_quality": self.analyze_solution_quality(),
            "llm_usage": self.analyze_llm_usage()
        }
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nAudit report saved to: {output_path}")
        return report
    
    def print_summary(self):
        """Print a human-readable summary of the audit."""
        print("\n" + "="*80)
        print("COLLABORATION AUDIT SUMMARY")
        print("="*80)
        
        print(f"\nTotal tasks analyzed: {len(self.logs)}")
        
        # Agent contributions
        print("\n--- Agent Contributions ---")
        agent_contrib = self.analyze_agent_contributions()
        for agent_name, stats in agent_contrib.items():
            print(f"\n{agent_name}:")
            print(f"  Total calls: {stats['total_calls']}")
            print(f"  Successful: {stats['successful_calls']}")
            print(f"  Errors: {stats['errors']}")
            print(f"  Avg output length: {stats['avg_output_length']} chars")
        
        # LLM usage
        print("\n--- LLM Usage ---")
        llm_stats = self.analyze_llm_usage()
        print(f"Total LLM calls: {llm_stats['total_llm_calls']}")
        print(f"Average per task: {llm_stats['avg_calls_per_task']}")
        
        # Solution quality
        print("\n--- Solution Quality ---")
        quality = self.analyze_solution_quality()
        print(f"Tasks with confidence scores: {quality['solutions_with_confidence']}")
        print(f"Average confidence: {quality['avg_confidence']}")
        print(f"Tasks with remaining concerns: {quality['solutions_with_concerns']}")
        
        if quality['approval_status_distribution']:
            print("\nReview approval status:")
            for status, count in quality['approval_status_distribution'].items():
                print(f"  {status}: {count}")
        
        print("\n" + "="*80 + "\n")


def main():
    """Main function for running auditor standalone."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Audit multi-agent collaboration logs")
    parser.add_argument(
        '--logs',
        type=str,
        required=True,
        help='Path to collaboration logs JSON file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='output/audit_report.json',
        help='Path to save audit report'
    )
    
    args = parser.parse_args()
    
    auditor = CollaborationAuditor(args.logs)
    auditor.print_summary()
    auditor.generate_audit_report(args.output)


if __name__ == "__main__":
    main()
