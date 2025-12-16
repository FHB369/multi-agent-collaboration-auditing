"""
Orchestrator for multi-agent collaboration system.
Manages the collaboration between agents and tracks all interactions.
"""

import json
import os
from datetime import datetime
from typing import Dict, Any, List
from agents import (
    AnalyzerAgent,
    PlannerAgent,
    CoderAgent,
    ReviewerAgent,
    IntegratorAgent
)


class MultiAgentOrchestrator:
    """
    Orchestrates the collaboration between multiple agents to solve SWE-bench tasks.
    Each agent processes in sequence and can call LLM only once per iteration.
    """
    
    def __init__(self, max_iterations: int = 5):
        """
        Initialize the orchestrator with all agents.
        
        Args:
            max_iterations: Maximum number of collaboration rounds
        """
        self.max_iterations = max_iterations
        
        # Initialize all agents in order of execution
        self.agents = [
            AnalyzerAgent(),
            PlannerAgent(),
            CoderAgent(),
            ReviewerAgent(),
            IntegratorAgent()
        ]
        
        self.collaboration_logs = []
        self.iteration_count = 0
        
    def solve_task(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Solve a SWE-bench task using multi-agent collaboration.
        
        Args:
            task_data: Dictionary containing the SWE-bench task information
            
        Returns:
            Dictionary containing the solution and all collaboration logs
        """
        task_id = task_data.get("instance_id", "unknown")
        print(f"\n{'='*80}")
        print(f"Starting multi-agent collaboration for task: {task_id}")
        print(f"{'='*80}\n")
        
        collaboration_context = {}
        iteration_logs = []
        
        # Single collaboration round (can be extended to multiple iterations)
        for iteration in range(1):
            print(f"\n--- Iteration {iteration + 1} ---\n")
            iteration_log = {
                "iteration": iteration + 1,
                "timestamp": datetime.utcnow().isoformat(),
                "agent_outputs": {}
            }
            
            # Reset LLM call counters for all agents
            for agent in self.agents:
                agent.reset_iteration_counter()
            
            # Execute agents in sequence
            for agent in self.agents:
                print(f"[{agent.agent_name}] Processing...")
                
                try:
                    # Agent processes the task with context from previous agents
                    agent_output = agent.process(task_data, collaboration_context)
                    
                    # Store agent output in collaboration context
                    collaboration_context[agent.agent_name] = agent_output
                    
                    # Log the agent's work
                    iteration_log["agent_outputs"][agent.agent_name] = agent_output
                    
                    print(f"[{agent.agent_name}] Complete - LLM calls: {agent.llm_calls_this_iteration}")
                    
                except Exception as e:
                    print(f"[{agent.agent_name}] Error: {str(e)}")
                    iteration_log["agent_outputs"][agent.agent_name] = {
                        "error": str(e),
                        "agent_name": agent.agent_name
                    }
            
            iteration_logs.append(iteration_log)
            self.iteration_count += 1
        
        # Compile final result
        final_solution = collaboration_context.get("Integrator", {}).get("metadata", {}).get("final_solution", {})
        
        result = {
            "task_id": task_id,
            "task_data": task_data,
            "solution": final_solution,
            "collaboration_logs": iteration_logs,
            "total_iterations": self.iteration_count,
            "timestamp": datetime.utcnow().isoformat(),
            "agent_statistics": self._get_agent_statistics()
        }
        
        self.collaboration_logs.append(result)
        
        print(f"\n{'='*80}")
        print(f"Task {task_id} completed!")
        print(f"{'='*80}\n")
        
        return result
    
    def _get_agent_statistics(self) -> Dict[str, Any]:
        """Get statistics about agent LLM usage."""
        stats = {}
        for agent in self.agents:
            stats[agent.agent_name] = {
                "total_llm_calls": agent.total_llm_calls,
                "role": agent.role_description
            }
        return stats
    
    def save_logs(self, output_path: str):
        """
        Save all collaboration logs to a JSON file.
        
        Args:
            output_path: Path to save the logs
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Convert logs to JSON-safe format
        safe_logs = self._make_json_safe(self.collaboration_logs)
        
        with open(output_path, 'w') as f:
            json.dump(safe_logs, f, indent=2)
        
        print(f"Logs saved to: {output_path}")
    
    def _make_json_safe(self, obj, seen=None):
        """
        Convert objects to JSON-safe format, handling circular references.
        
        Args:
            obj: Object to convert
            seen: Set of already seen object IDs
            
        Returns:
            JSON-safe object
        """
        if seen is None:
            seen = set()
        
        obj_id = id(obj)
        
        # Check for circular reference
        if obj_id in seen:
            return "<circular reference>"
        
        # Handle different types
        if isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        
        if isinstance(obj, dict):
            seen.add(obj_id)
            result = {}
            for key, value in obj.items():
                try:
                    result[str(key)] = self._make_json_safe(value, seen.copy())
                except:
                    result[str(key)] = str(value)
            return result
        
        if isinstance(obj, (list, tuple)):
            seen.add(obj_id)
            return [self._make_json_safe(item, seen.copy()) for item in obj]
        
        # For other objects, try to convert to string
        try:
            return str(obj)
        except:
            return "<unserializable>"
    
    def save_logs_jsonl(self, output_path: str):
        """
        Save logs in JSONL format (one JSON object per line).
        
        Args:
            output_path: Path to save the logs
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            for log_entry in self.collaboration_logs:
                f.write(json.dumps(log_entry) + '\n')
        
        print(f"JSONL logs saved to: {output_path}")
    
    def get_summary_statistics(self) -> Dict[str, Any]:
        """Get summary statistics for all processed tasks."""
        total_tasks = len(self.collaboration_logs)
        
        total_llm_calls = sum(
            agent.total_llm_calls for agent in self.agents
        )
        
        return {
            "total_tasks_processed": total_tasks,
            "total_llm_calls": total_llm_calls,
            "average_llm_calls_per_task": total_llm_calls / total_tasks if total_tasks > 0 else 0,
            "agents": [agent.agent_name for agent in self.agents],
            "agent_statistics": self._get_agent_statistics()
        }
