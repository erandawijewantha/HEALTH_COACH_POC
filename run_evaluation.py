import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.evaluation.metrics import main as run_metrics
from src.evaluation.visualization import main as run_visualization

if __name__ == "__main__":
    print("-"*80)
    print("HEALTH COACH EVALUATION")
    print("-"*80)

    print("\n Running evaluation metrics")
    print("-"*80)
    run_metrics()

    print("\n Generating visualizations")
    print("-"*80)
    run_visualization()

    print("\n" + "-"*80)
    print("EVALUATION COMPLETE!")