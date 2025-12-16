"""
Configuration settings for multi-agent system.
Customize agent behavior and system parameters here.
"""

# Agent temperature settings (controls creativity/randomness)
AGENT_TEMPERATURES = {
    "Analyzer": 0.3,      # Lower temperature for structured analysis
    "Planner": 0.4,       # Slightly higher for creative planning
    "Coder": 0.2,         # Low temperature for precise code
    "Reviewer": 0.3,      # Analytical review
    "Integrator": 0.3     # Balanced integration
}

# Maximum tokens for each agent
AGENT_MAX_TOKENS = {
    "Analyzer": 2000,
    "Planner": 2000,
    "Coder": 3000,        # More tokens for code generation
    "Reviewer": 2000,
    "Integrator": 3000    # More tokens for complete solution
}

# System prompts for each agent (can be customized)
SYSTEM_PROMPTS = {
    "Analyzer": "You are an expert software engineer analyzing code issues.",
    "Planner": "You are an expert software architect.",
    "Coder": "You are an expert software engineer.",
    "Reviewer": "You are a senior software engineer reviewing code.",
    "Integrator": "You are a technical lead finalizing a solution."
}

# Collaboration settings
MAX_ITERATIONS = 5
COLLABORATION_ROUNDS = 1  # Can be increased for iterative refinement

# Logging settings
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Output settings
OUTPUT_DIRECTORY = "output"
SAVE_JSONL = True
SAVE_JSON = True
SAVE_STATISTICS = True

# Dataset settings
DEFAULT_DATASET = "princeton-nlp/SWE-bench_Lite"
DEFAULT_SPLIT = "test"
CACHE_DIR = "cache"

# Azure OpenAI settings (loaded from environment)
# These are fallbacks if environment variables are not set
DEFAULT_API_VERSION = "2024-02-15-preview"
DEFAULT_DEPLOYMENT_NAME = "gpt-5-mini"

# Task filtering
TASK_FILTERS = {
    "max_problem_length": 5000,  # Skip tasks with very long descriptions
    "min_problem_length": 50,    # Skip tasks with very short descriptions
    "supported_languages": ["python", "javascript", "java", "go", "rust"],
}

# Retry settings
MAX_RETRIES = 3
RETRY_DELAY = 1  # seconds

# Performance settings
ENABLE_CACHING = True
BATCH_SIZE = 1  # Process tasks one at a time

# Feature flags
ENABLE_MULTI_ITERATION = False  # Set to True to enable multiple collaboration rounds
ENABLE_AGENT_MEMORY = False     # Future feature: agents remember across tasks
ENABLE_PARALLEL_AGENTS = False  # Future feature: parallel agent execution
