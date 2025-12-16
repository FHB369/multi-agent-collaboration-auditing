"""
Advanced auditing system with AI/ML-based techniques.
Extends the basic auditor with sophisticated analysis methods.
"""

import json
import numpy as np
from typing import Dict, Any, List, Tuple
from collections import defaultdict

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not installed. Install with: pip install scikit-learn")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not installed. Install with: pip install sentence-transformers")


class AdvancedAuditor:
    """Advanced auditing with AI/ML techniques."""
    
    def __init__(self, logs_path: str):
        """Initialize advanced auditor."""
        with open(logs_path, 'r') as f:
            self.logs = json.load(f)
        
        print(f"Loaded {len(self.logs)} task logs for advanced analysis")
        
        # Initialize components
        if SKLEARN_AVAILABLE:
            self.scaler = StandardScaler()
            self.anomaly_detector = IsolationForest(
                contamination=0.1,
                random_state=42
            )
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            print("Loading sentence transformer model...")
            self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def extract_features(self, logs: List[Dict]) -> np.ndarray:
        """Extract numerical features for ML analysis."""
        if not SKLEARN_AVAILABLE:
            print("sklearn not available, skipping feature extraction")
            return None
        
        features_list = []
        
        for log in logs:
            features = self._extract_single_log_features(log)
            features_list.append(features)
        
        return np.array(features_list)
    
    def _extract_single_log_features(self, log: Dict) -> List[float]:
        """Extract features from a single log."""
        features = []
        
        # Basic stats
        total_llm_calls = 0
        total_output_length = 0
        total_reasoning_length = 0
        num_errors = 0
        
        for iteration in log.get('collaboration_logs', []):
            for agent_name, agent_output in iteration.get('agent_outputs', {}).items():
                total_llm_calls += agent_output.get('llm_calls_this_iteration', 0)
                total_output_length += len(agent_output.get('output', ''))
                total_reasoning_length += len(agent_output.get('reasoning', ''))
                if 'error' in agent_output:
                    num_errors += 1
        
        features.extend([
            total_llm_calls,
            total_output_length,
            total_reasoning_length,
            num_errors,
            len(log.get('collaboration_logs', []))
        ])
        
        # Solution quality features
        solution = log.get('solution', {})
        confidence = solution.get('confidence_score', 50)
        features.append(confidence)
        
        # Problem complexity (estimated from statement length)
        problem_length = len(log.get('task_data', {}).get('problem_statement', ''))
        features.append(problem_length)
        
        return features
    
    def detect_anomalies(self) -> Dict[str, Any]:
        """Detect anomalous agent behaviors using ML."""
        if not SKLEARN_AVAILABLE:
            return {"error": "sklearn not installed"}
        
        print("\n" + "="*60)
        print("ANOMALY DETECTION (ML-based)")
        print("="*60)
        
        # Extract features
        features = self.extract_features(self.logs)
        if features is None:
            return {"error": "Feature extraction failed"}
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Train anomaly detector
        predictions = self.anomaly_detector.fit_predict(features_scaled)
        
        # Get anomaly scores
        scores = self.anomaly_detector.score_samples(features_scaled)
        
        # Identify anomalies (-1 indicates anomaly)
        anomaly_indices = np.where(predictions == -1)[0]
        
        results = {
            'total_logs': len(self.logs),
            'num_anomalies': len(anomaly_indices),
            'anomaly_rate': len(anomaly_indices) / len(self.logs),
            'anomalous_tasks': []
        }
        
        for idx in anomaly_indices:
            results['anomalous_tasks'].append({
                'task_id': self.logs[idx].get('task_id'),
                'anomaly_score': float(scores[idx]),
                'index': int(idx)
            })
        
        # Sort by anomaly score
        results['anomalous_tasks'].sort(key=lambda x: x['anomaly_score'])
        
        print(f"\nDetected {len(anomaly_indices)} anomalies out of {len(self.logs)} tasks")
        print(f"Anomaly rate: {results['anomaly_rate']:.2%}")
        
        if anomaly_indices.size > 0:
            print("\nTop 5 most anomalous tasks:")
            for task in results['anomalous_tasks'][:5]:
                print(f"  - {task['task_id']}: score={task['anomaly_score']:.3f}")
        
        return results
    
    def analyze_semantic_consistency(self) -> Dict[str, Any]:
        """Analyze semantic consistency between agents."""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            return {"error": "sentence-transformers not installed"}
        
        print("\n" + "="*60)
        print("SEMANTIC CONSISTENCY ANALYSIS")
        print("="*60)
        
        inconsistency_scores = []
        task_inconsistencies = []
        
        for log in self.logs:
            consistency = self._check_task_consistency(log)
            if consistency:
                avg_score = np.mean(list(consistency['scores'].values()))
                inconsistency_scores.append(avg_score)
                
                # Flag high inconsistency
                if avg_score < 0.5:
                    task_inconsistencies.append({
                        'task_id': log.get('task_id'),
                        'avg_consistency': float(avg_score),
                        'problem_pairs': [
                            {'pair': k, 'score': float(v)}
                            for k, v in consistency['scores'].items()
                            if v < 0.5
                        ]
                    })
        
        results = {
            'total_tasks': len(self.logs),
            'avg_consistency': float(np.mean(inconsistency_scores)) if inconsistency_scores else 0,
            'min_consistency': float(np.min(inconsistency_scores)) if inconsistency_scores else 0,
            'max_consistency': float(np.max(inconsistency_scores)) if inconsistency_scores else 0,
            'num_inconsistent_tasks': len(task_inconsistencies),
            'inconsistent_tasks': sorted(
                task_inconsistencies,
                key=lambda x: x['avg_consistency']
            )[:10]  # Top 10 most inconsistent
        }
        
        print(f"\nAverage consistency score: {results['avg_consistency']:.3f}")
        print(f"Tasks with low consistency: {results['num_inconsistent_tasks']}")
        
        if task_inconsistencies:
            print("\nMost inconsistent tasks:")
            for task in results['inconsistent_tasks'][:5]:
                print(f"  - {task['task_id']}: {task['avg_consistency']:.3f}")
        
        return results
    
    def _check_task_consistency(self, log: Dict) -> Dict[str, Any]:
        """Check semantic consistency for a single task."""
        # Extract agent outputs
        agent_texts = {}
        
        for iteration in log.get('collaboration_logs', []):
            for agent_name, output in iteration.get('agent_outputs', {}).items():
                # Combine output and reasoning
                text = output.get('output', '') + ' ' + output.get('reasoning', '')
                if text.strip():
                    agent_texts[agent_name] = text
        
        if len(agent_texts) < 2:
            return None
        
        # Compute embeddings
        embeddings = {}
        for agent_name, text in agent_texts.items():
            embeddings[agent_name] = self.semantic_model.encode(text)
        
        # Compute pairwise similarities
        scores = {}
        agent_names = list(embeddings.keys())
        
        for i in range(len(agent_names)):
            for j in range(i + 1, len(agent_names)):
                agent1, agent2 = agent_names[i], agent_names[j]
                sim = cosine_similarity(
                    [embeddings[agent1]],
                    [embeddings[agent2]]
                )[0][0]
                scores[f"{agent1}_vs_{agent2}"] = sim
        
        return {'scores': scores}
    
    def analyze_agent_dependencies(self) -> Dict[str, Any]:
        """Analyze dependencies and information flow between agents."""
        print("\n" + "="*60)
        print("AGENT DEPENDENCY ANALYSIS")
        print("="*60)
        
        # Track agent execution patterns
        execution_sequences = []
        agent_pairs = defaultdict(int)
        
        for log in self.logs:
            sequence = []
            for iteration in log.get('collaboration_logs', []):
                agents = list(iteration.get('agent_outputs', {}).keys())
                sequence.extend(agents)
                
                # Count sequential pairs
                for i in range(len(agents) - 1):
                    pair = (agents[i], agents[i+1])
                    agent_pairs[pair] += 1
            
            execution_sequences.append(sequence)
        
        # Most common sequences
        from collections import Counter
        sequence_counter = Counter([tuple(seq) for seq in execution_sequences])
        
        results = {
            'total_sequences': len(execution_sequences),
            'unique_sequences': len(sequence_counter),
            'most_common_sequence': sequence_counter.most_common(1)[0] if sequence_counter else None,
            'agent_pair_frequencies': {
                f"{pair[0]} → {pair[1]}": count
                for pair, count in sorted(
                    agent_pairs.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
            }
        }
        
        print(f"\nTotal execution sequences: {results['total_sequences']}")
        print(f"Unique sequences: {results['unique_sequences']}")
        
        if results['most_common_sequence']:
            seq, count = results['most_common_sequence']
            print(f"\nMost common sequence ({count} times):")
            print(f"  {' → '.join(seq)}")
        
        print("\nMost frequent agent transitions:")
        for pair, count in list(results['agent_pair_frequencies'].items())[:5]:
            print(f"  {pair}: {count}")
        
        return results
    
    def predict_quality_early(self) -> Dict[str, Any]:
        """Predict final quality from early agent outputs."""
        if not SKLEARN_AVAILABLE:
            return {"error": "sklearn not installed"}
        
        print("\n" + "="*60)
        print("EARLY QUALITY PREDICTION")
        print("="*60)
        
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import cross_val_score
        
        # Extract early features and targets
        X = []
        y = []
        
        for log in self.logs:
            early_features = self._extract_early_features(log)
            target = self._extract_quality_target(log)
            
            if early_features and target is not None:
                X.append(early_features)
                y.append(target)
        
        if len(X) < 10:
            return {"error": "Not enough data for prediction"}
        
        X = np.array(X)
        y = np.array(y)
        
        # Train model with cross-validation
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        scores = cross_val_score(model, X, y, cv=min(5, len(X)), 
                                 scoring='neg_mean_squared_error')
        rmse = np.sqrt(-scores.mean())
        
        # Fit on all data
        model.fit(X, y)
        
        # Feature importance
        feature_names = [
            'num_requirements', 'num_constraints', 'num_edge_cases',
            'analyzer_output_length', 'num_implementation_steps',
            'num_files_to_modify', 'complexity_score'
        ]
        
        importance = dict(zip(
            feature_names[:len(model.feature_importances_)],
            model.feature_importances_
        ))
        
        results = {
            'model_rmse': float(rmse),
            'num_training_samples': len(X),
            'feature_importance': {
                k: float(v) for k, v in sorted(
                    importance.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
            },
            'prediction_feasibility': 'Good' if rmse < 20 else 'Poor'
        }
        
        print(f"\nModel RMSE: {rmse:.2f}")
        print(f"Training samples: {len(X)}")
        print(f"Prediction feasibility: {results['prediction_feasibility']}")
        
        print("\nMost important early features:")
        for feat, imp in list(results['feature_importance'].items())[:5]:
            print(f"  {feat}: {imp:.3f}")
        
        return results
    
    def _extract_early_features(self, log: Dict) -> List[float]:
        """Extract features from early agents (Analyzer, Planner)."""
        features = []
        
        # Get Analyzer output
        analyzer = self._get_agent_output(log, 'Analyzer')
        if analyzer:
            analysis = analyzer.get('metadata', {}).get('analysis', {})
            features.extend([
                len(analysis.get('requirements', [])),
                len(analysis.get('constraints', [])),
                len(analysis.get('edge_cases', [])),
                len(analyzer.get('output', ''))
            ])
        else:
            features.extend([0, 0, 0, 0])
        
        # Get Planner output
        planner = self._get_agent_output(log, 'Planner')
        if planner:
            plan = planner.get('metadata', {}).get('plan', {})
            complexity_map = {'Low': 1, 'Medium': 2, 'High': 3}
            features.extend([
                len(plan.get('implementation_steps', [])),
                len(plan.get('files_to_modify', [])),
                complexity_map.get(plan.get('estimated_complexity', 'Medium'), 2)
            ])
        else:
            features.extend([0, 0, 2])
        
        return features
    
    def _extract_quality_target(self, log: Dict) -> float:
        """Extract final quality score."""
        integrator = self._get_agent_output(log, 'Integrator')
        if integrator:
            solution = integrator.get('metadata', {}).get('final_solution', {})
            return solution.get('confidence_score', 50)
        return None
    
    def _get_agent_output(self, log: Dict, agent_name: str) -> Dict:
        """Get specific agent output from log."""
        for iteration in log.get('collaboration_logs', []):
            for name, output in iteration.get('agent_outputs', {}).items():
                if agent_name in name:
                    return output
        return None
    
    def generate_comprehensive_report(self, output_path: str):
        """Generate comprehensive audit report with all analyses."""
        print("\n" + "="*60)
        print("GENERATING COMPREHENSIVE AUDIT REPORT")
        print("="*60)
        
        report = {
            'summary': {
                'total_tasks': len(self.logs),
                'timestamp': self._get_timestamp()
            }
        }
        
        # Run all analyses
        if SKLEARN_AVAILABLE:
            report['anomaly_detection'] = self.detect_anomalies()
            report['quality_prediction'] = self.predict_quality_early()
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            report['semantic_consistency'] = self.analyze_semantic_consistency()
        
        report['dependency_analysis'] = self.analyze_agent_dependencies()
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nComprehensive report saved to: {output_path}")
        return report
    
    def _get_timestamp(self):
        """Get current timestamp."""
        from datetime import datetime
        return datetime.utcnow().isoformat()


def main():
    """Main function for advanced auditor."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Advanced AI/ML-based auditing for multi-agent collaboration"
    )
    parser.add_argument(
        '--logs',
        type=str,
        required=True,
        help='Path to collaboration logs JSON file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='output/advanced_audit_report.json',
        help='Path to save comprehensive audit report'
    )
    parser.add_argument(
        '--anomaly-only',
        action='store_true',
        help='Run only anomaly detection'
    )
    parser.add_argument(
        '--semantic-only',
        action='store_true',
        help='Run only semantic consistency check'
    )
    
    args = parser.parse_args()
    
    # Check dependencies
    if not SKLEARN_AVAILABLE and not SENTENCE_TRANSFORMERS_AVAILABLE:
        print("\nError: No ML libraries installed!")
        print("Install with:")
        print("  pip install scikit-learn sentence-transformers")
        return
    
    # Initialize auditor
    auditor = AdvancedAuditor(args.logs)
    
    # Run specific analysis or comprehensive report
    if args.anomaly_only:
        auditor.detect_anomalies()
    elif args.semantic_only:
        auditor.analyze_semantic_consistency()
    else:
        auditor.generate_comprehensive_report(args.output)


if __name__ == "__main__":
    main()
