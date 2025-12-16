"""
Base Agent class for multi-agent SWE-bench system.
Each agent can call the LLM only once per iteration.
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()


class BaseAgent:
    """Base class for all agents in the system."""
    
    def __init__(self, agent_name: str, role_description: str):
        """
        Initialize the base agent.
        
        Args:
            agent_name: Unique identifier for the agent
            role_description: Description of the agent's role and capabilities
        """
        self.agent_name = agent_name
        self.role_description = role_description
        self.llm_calls_this_iteration = 0
        self.total_llm_calls = 0
        
        # Initialize Azure OpenAI client
        self.client = AzureOpenAI(
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY")
        )
        
        self.deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-5-mini")
        
    def reset_iteration_counter(self):
        """Reset the LLM call counter for a new iteration."""
        self.llm_calls_this_iteration = 0
    
    def can_call_llm(self) -> bool:
        """Check if the agent can still call the LLM in this iteration."""
        return self.llm_calls_this_iteration < 1
    
    def call_llm(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> Optional[str]:
        """
        Call the Azure OpenAI LLM with rate limiting.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            
        Returns:
            Response text or None if call limit exceeded
        """
        if not self.can_call_llm():
            print(f"[{self.agent_name}] LLM call limit reached for this iteration")
            return None
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            self.llm_calls_this_iteration += 1
            self.total_llm_calls += 1
            
            return response.choices[0].message.content
        
        except Exception as e:
            print(f"[{self.agent_name}] Error calling LLM: {str(e)}")
            return None
    
    def process(
        self,
        task_data: Dict[str, Any],
        collaboration_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Process the task. Must be implemented by subclasses.
        
        Args:
            task_data: The SWE-bench task information
            collaboration_context: Shared context from other agents
            
        Returns:
            Dictionary with agent's output and metadata
        """
        raise NotImplementedError("Subclasses must implement process method")
    
    def create_log_entry(
        self,
        input_data: Dict[str, Any],
        output: str,
        reasoning: str,
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Create a standardized log entry for auditing.
        
        Args:
            input_data: Input received by the agent
            output: Output produced by the agent
            reasoning: Agent's reasoning process
            metadata: Additional metadata
            
        Returns:
            Structured log entry
        """
        return {
            "agent_name": self.agent_name,
            "timestamp": datetime.utcnow().isoformat(),
            "input": input_data,
            "output": output,
            "reasoning": reasoning,
            "llm_calls_this_iteration": self.llm_calls_this_iteration,
            "total_llm_calls": self.total_llm_calls,
            "metadata": metadata or {}
        }
