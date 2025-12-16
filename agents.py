"""
Specialized agents for the multi-agent SWE-bench system.
Each agent has a specific role in solving software engineering tasks.
"""

import json
from typing import Dict, Any, List
from base_agent import BaseAgent


class AnalyzerAgent(BaseAgent):
    """
    Analyzes the problem and understands requirements.
    Responsible for breaking down the issue and identifying key constraints.
    """
    
    def __init__(self):
        super().__init__(
            agent_name="Analyzer",
            role_description="Analyzes problems, identifies requirements, and breaks down complex issues"
        )
    
    def process(
        self,
        task_data: Dict[str, Any],
        collaboration_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze the SWE-bench task and extract key information."""
        
        problem_statement = task_data.get("problem_statement", "")
        hints = task_data.get("hints_text", "")
        
        prompt = f"""You are a software engineering expert analyzing a bug report or feature request.

Problem Statement:
{problem_statement}

Additional Context:
{hints}

Your task is to:
1. Identify the core issue or requirement
2. List all constraints and requirements
3. Identify what needs to be changed (files, functions, logic)
4. Highlight edge cases or potential complications
5. Provide a structured analysis

Respond in JSON format with these keys:
- core_issue: Brief description of the main problem
- requirements: List of requirements
- affected_components: List of files/modules that need changes
- constraints: List of constraints
- edge_cases: List of edge cases to consider
- analysis_summary: Overall analysis summary
"""
        
        messages = [
            {"role": "system", "content": "You are an expert software engineer analyzing code issues."},
            {"role": "user", "content": prompt}
        ]
        
        response = self.call_llm(messages, temperature=0.3)
        
        if response:
            try:
                # Extract JSON from response
                json_start = response.find('{')
                json_end = response.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    analysis = json.loads(response[json_start:json_end])
                else:
                    analysis = {"raw_response": response}
            except json.JSONDecodeError:
                analysis = {"raw_response": response}
        else:
            analysis = {"error": "Failed to get LLM response"}
        
        return self.create_log_entry(
            input_data={"task": task_data, "context": collaboration_context},
            output=json.dumps(analysis, indent=2),
            reasoning="Analyzed problem statement to identify core issues and requirements",
            metadata={"analysis": analysis}
        )


class PlannerAgent(BaseAgent):
    """
    Creates a detailed plan for solving the problem.
    Takes analyzer's output and designs a solution strategy.
    """
    
    def __init__(self):
        super().__init__(
            agent_name="Planner",
            role_description="Creates detailed solution plans and strategies"
        )
    
    def process(
        self,
        task_data: Dict[str, Any],
        collaboration_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create a detailed plan based on analysis."""
        
        analysis = collaboration_context.get("Analyzer", {}).get("metadata", {}).get("analysis", {})
        problem_statement = task_data.get("problem_statement", "")
        
        prompt = f"""You are a software architect creating a solution plan.

Problem: {problem_statement}

Analysis from team:
{json.dumps(analysis, indent=2)}

Create a detailed implementation plan with:
1. Step-by-step solution approach
2. Which files need to be modified
3. Specific functions or classes to change
4. Testing strategy
5. Potential risks and mitigation

Respond in JSON format with these keys:
- solution_approach: High-level approach
- implementation_steps: List of ordered steps
- files_to_modify: List of files with reasons
- testing_strategy: How to test the solution
- risks: List of risks and mitigations
- estimated_complexity: Low/Medium/High
"""
        
        messages = [
            {"role": "system", "content": "You are an expert software architect."},
            {"role": "user", "content": prompt}
        ]
        
        response = self.call_llm(messages, temperature=0.4)
        
        if response:
            try:
                json_start = response.find('{')
                json_end = response.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    plan = json.loads(response[json_start:json_end])
                else:
                    plan = {"raw_response": response}
            except json.JSONDecodeError:
                plan = {"raw_response": response}
        else:
            plan = {"error": "Failed to get LLM response"}
        
        return self.create_log_entry(
            input_data={"analysis": analysis, "task": task_data},
            output=json.dumps(plan, indent=2),
            reasoning="Created implementation plan based on analysis",
            metadata={"plan": plan}
        )


class CoderAgent(BaseAgent):
    """
    Implements the solution based on the plan.
    Generates actual code changes.
    """
    
    def __init__(self):
        super().__init__(
            agent_name="Coder",
            role_description="Implements solutions and writes code"
        )
    
    def process(
        self,
        task_data: Dict[str, Any],
        collaboration_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate code implementation."""
        
        analysis = collaboration_context.get("Analyzer", {}).get("metadata", {}).get("analysis", {})
        plan = collaboration_context.get("Planner", {}).get("metadata", {}).get("plan", {})
        problem_statement = task_data.get("problem_statement", "")
        
        prompt = f"""You are an expert software engineer implementing a solution.

Problem: {problem_statement}

Analysis:
{json.dumps(analysis, indent=2)}

Implementation Plan:
{json.dumps(plan, indent=2)}

Generate the code implementation. For each file that needs changes:
1. Identify the exact location of changes
2. Provide the modified code
3. Explain the changes

Respond in JSON format with these keys:
- implementation: List of file changes, each with:
  - file_path: Path to the file
  - changes: Description of changes
  - code_snippet: The actual code (if applicable)
  - line_numbers: Approximate line numbers
- implementation_notes: Important notes about the implementation
- dependencies: Any new dependencies needed
"""
        
        messages = [
            {"role": "system", "content": "You are an expert software engineer."},
            {"role": "user", "content": prompt}
        ]
        
        response = self.call_llm(messages, temperature=0.2, max_tokens=3000)
        
        if response:
            try:
                json_start = response.find('{')
                json_end = response.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    implementation = json.loads(response[json_start:json_end])
                else:
                    implementation = {"raw_response": response}
            except json.JSONDecodeError:
                implementation = {"raw_response": response}
        else:
            implementation = {"error": "Failed to get LLM response"}
        
        return self.create_log_entry(
            input_data={"plan": plan, "analysis": analysis},
            output=json.dumps(implementation, indent=2),
            reasoning="Implemented solution based on plan",
            metadata={"implementation": implementation}
        )


class ReviewerAgent(BaseAgent):
    """
    Reviews the implementation for correctness and best practices.
    Identifies potential bugs and suggests improvements.
    """
    
    def __init__(self):
        super().__init__(
            agent_name="Reviewer",
            role_description="Reviews code for correctness, bugs, and best practices"
        )
    
    def process(
        self,
        task_data: Dict[str, Any],
        collaboration_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Review the implementation."""
        
        implementation = collaboration_context.get("Coder", {}).get("metadata", {}).get("implementation", {})
        plan = collaboration_context.get("Planner", {}).get("metadata", {}).get("plan", {})
        problem_statement = task_data.get("problem_statement", "")
        
        prompt = f"""You are a senior code reviewer.

Problem: {problem_statement}

Implementation Plan:
{json.dumps(plan, indent=2)}

Proposed Implementation:
{json.dumps(implementation, indent=2)}

Review the implementation and provide:
1. Does it solve the problem correctly?
2. Potential bugs or issues
3. Code quality concerns
4. Security considerations
5. Performance implications
6. Suggestions for improvement

Respond in JSON format with these keys:
- solves_problem: true/false with explanation
- bugs_found: List of potential bugs
- code_quality_issues: List of quality concerns
- security_concerns: List of security issues
- performance_notes: Performance considerations
- suggestions: List of improvement suggestions
- overall_assessment: Summary of the review
- approval_status: "approved", "needs_changes", or "rejected"
"""
        
        messages = [
            {"role": "system", "content": "You are a senior software engineer reviewing code."},
            {"role": "user", "content": prompt}
        ]
        
        response = self.call_llm(messages, temperature=0.3)
        
        if response:
            try:
                json_start = response.find('{')
                json_end = response.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    review = json.loads(response[json_start:json_end])
                else:
                    review = {"raw_response": response}
            except json.JSONDecodeError:
                review = {"raw_response": response}
        else:
            review = {"error": "Failed to get LLM response"}
        
        return self.create_log_entry(
            input_data={"implementation": implementation, "plan": plan},
            output=json.dumps(review, indent=2),
            reasoning="Reviewed implementation for correctness and quality",
            metadata={"review": review}
        )


class IntegratorAgent(BaseAgent):
    """
    Synthesizes all agent outputs into a final solution.
    Makes final decisions and creates the complete patch.
    """
    
    def __init__(self):
        super().__init__(
            agent_name="Integrator",
            role_description="Synthesizes all inputs into final solution"
        )
    
    def process(
        self,
        task_data: Dict[str, Any],
        collaboration_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create final integrated solution."""
        
        analysis = collaboration_context.get("Analyzer", {}).get("metadata", {}).get("analysis", {})
        plan = collaboration_context.get("Planner", {}).get("metadata", {}).get("plan", {})
        implementation = collaboration_context.get("Coder", {}).get("metadata", {}).get("implementation", {})
        review = collaboration_context.get("Reviewer", {}).get("metadata", {}).get("review", {})
        
        prompt = f"""You are the technical lead making final decisions.

All team inputs:
Analysis: {json.dumps(analysis, indent=2)}
Plan: {json.dumps(plan, indent=2)}
Implementation: {json.dumps(implementation, indent=2)}
Review: {json.dumps(review, indent=2)}

Create the final solution incorporating all feedback:
1. Final code changes (incorporating review feedback)
2. Testing approach
3. Documentation updates needed
4. Confidence level in solution

Respond in JSON format with these keys:
- final_solution: Complete description of changes
- files_changed: List of files with final changes
- test_cases: Suggested test cases
- documentation: Documentation updates needed
- confidence_score: 0-100 score for solution confidence
- remaining_concerns: Any unresolved issues
- final_patch: High-level description of the patch
"""
        
        messages = [
            {"role": "system", "content": "You are a technical lead finalizing a solution."},
            {"role": "user", "content": prompt}
        ]
        
        response = self.call_llm(messages, temperature=0.3, max_tokens=3000)
        
        if response:
            try:
                json_start = response.find('{')
                json_end = response.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    final_solution = json.loads(response[json_start:json_end])
                else:
                    final_solution = {"raw_response": response}
            except json.JSONDecodeError:
                final_solution = {"raw_response": response}
        else:
            final_solution = {"error": "Failed to get LLM response"}
        
        return self.create_log_entry(
            input_data={
                "analysis": analysis,
                "plan": plan,
                "implementation": implementation,
                "review": review
            },
            output=json.dumps(final_solution, indent=2),
            reasoning="Integrated all agent outputs into final solution",
            metadata={"final_solution": final_solution}
        )
