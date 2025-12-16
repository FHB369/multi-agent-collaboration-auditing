"""
Utility for loading and processing SWE-bench datasets.
Supports loading from HuggingFace datasets library.
"""

import json
import os
from typing import List, Dict, Any, Optional


class SWEBenchLoader:
    """Loader for SWE-bench dataset."""
    
    @staticmethod
    def load_from_huggingface(
        dataset_name: str = "princeton-nlp/SWE-bench_Lite",
        split: str = "test",
        cache_dir: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Load SWE-bench dataset from HuggingFace.
        
        Args:
            dataset_name: Name of the dataset on HuggingFace
            split: Dataset split to load
            cache_dir: Cache directory for dataset
            
        Returns:
            List of task dictionaries
        """
        try:
            from datasets import load_dataset
            
            print(f"Loading {dataset_name} ({split} split)...")
            dataset = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
            
            tasks = []
            for item in dataset:
                tasks.append(dict(item))
            
            print(f"Loaded {len(tasks)} tasks")
            return tasks
            
        except ImportError:
            print("Error: 'datasets' library not installed.")
            print("Install it with: pip install datasets")
            return []
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            return []
    
    @staticmethod
    def save_to_jsonl(tasks: List[Dict[str, Any]], output_path: str):
        """
        Save tasks to JSONL format.
        
        Args:
            tasks: List of task dictionaries
            output_path: Path to save the file
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            for task in tasks:
                f.write(json.dumps(task) + '\n')
        
        print(f"Saved {len(tasks)} tasks to {output_path}")
    
    @staticmethod
    def filter_tasks(
        tasks: List[Dict[str, Any]],
        repo_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Filter tasks based on criteria.
        
        Args:
            tasks: List of task dictionaries
            repo_filter: Filter by repository name (substring match)
            language_filter: Filter by programming language
            limit: Maximum number of tasks to return
            
        Returns:
            Filtered list of tasks
        """
        filtered = tasks
        
        if repo_filter:
            filtered = [
                t for t in filtered 
                if repo_filter.lower() in t.get('repo', '').lower()
            ]
        
        if language_filter:
            filtered = [
                t for t in filtered 
                if language_filter.lower() in t.get('language', '').lower()
            ]
        
        if limit:
            filtered = filtered[:limit]
        
        return filtered


def download_swe_bench_lite():
    """
    Download SWE-bench Lite dataset and save it locally.
    This is a convenience function for getting started.
    """
    loader = SWEBenchLoader()
    
    print("Downloading SWE-bench Lite dataset...")
    tasks = loader.load_from_huggingface(
        dataset_name="princeton-nlp/SWE-bench_Lite",
        split="test"
    )
    
    if tasks:
        output_path = "data/swe_bench_lite.jsonl"
        loader.save_to_jsonl(tasks, output_path)
        print(f"\nDataset downloaded successfully!")
        print(f"You can now run: python main.py --input {output_path}")
    else:
        print("\nFailed to download dataset.")


if __name__ == "__main__":
    download_swe_bench_lite()
