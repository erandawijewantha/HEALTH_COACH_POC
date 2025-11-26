# visualization.py
# Generate visualizations and enhanced report from evaluation results

import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, Any
import os
from datetime import datetime

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

def load_evaluation_results(filename: str = "outputs/evaluation/evaluation_report.json") -> Dict[str, Any]:
    """
    Load evaluation results from JSON file.
    
    Args:
        filename: path to evaluation report
    
    Returns:
        dictionary with evaluation results
    """
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading results: {str(e)}")
        return None

def plot_latency_distribution(results: Dict[str, Any], output_dir: str = "outputs/evaluation/charts"):
    """
    Plot latency distribution histogram and box plot.
    """
    # Extract latency data
    latencies = [detail['latency_seconds'] for detail in results['evaluation_details']]
    
    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(latencies, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0].axvline(results['latency']['mean_seconds'], color='red', 
                    linestyle='--', linewidth=2, label=f"Mean: {results['latency']['mean_seconds']}s")
    axes[0].axvline(results['latency']['median_seconds'], color='green', 
                    linestyle='--', linewidth=2, label=f"Median: {results['latency']['median_seconds']}s")
    axes[0].axvline(results['latency']['p95_seconds'], color='orange', 
                    linestyle='--', linewidth=2, label=f"P95: {results['latency']['p95_seconds']}s")
    axes[0].set_xlabel('Latency (seconds)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Latency Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    box = axes[1].boxplot(latencies, vert=True, patch_artist=True)
    box['boxes'][0].set_facecolor('lightblue')
    axes[1].set_ylabel('Latency (seconds)')
    axes[1].set_title('Latency Box Plot')
    axes[1].grid(True, alpha=0.3)
    
    # Add statistics as text
    stats_text = f"Min: {results['latency']['min_seconds']}s\n"
    stats_text += f"Max: {results['latency']['max_seconds']}s\n"
    stats_text += f"Mean: {results['latency']['mean_seconds']}s\n"
    stats_text += f"P95: {results['latency']['p95_seconds']}s"
    axes[1].text(1.15, np.median(latencies), stats_text, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/latency_distribution.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/latency_distribution.png")
    plt.close()

def plot_metrics_overview(results: Dict[str, Any], output_dir: str = "outputs/evaluation/charts"):
    """
    Plot overview of all metrics (relevance, BLEU, trust).
    """
    # Extract data
    details = results['evaluation_details']
    relevance_scores = [d['relevance_score'] for d in details]
    bleu_scores = [d['bleu_score'] for d in details if d['bleu_score'] is not None]
    trust_scores = [d['trust_score'] for d in details]
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Relevance scores
    axes[0].hist(relevance_scores, bins=15, color='mediumseagreen', edgecolor='black', alpha=0.7)
    axes[0].axvline(results['relevance']['mean_score'], color='red', 
                    linestyle='--', linewidth=2, label=f"Mean: {results['relevance']['mean_score']}")
    axes[0].set_xlabel('Relevance Score')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Relevance Score Distribution (Cosine Similarity)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # BLEU scores
    axes[1].hist(bleu_scores, bins=15, color='coral', edgecolor='black', alpha=0.7)
    axes[1].axvline(results['bleu']['mean_score'], color='red', 
                    linestyle='--', linewidth=2, label=f"Mean: {results['bleu']['mean_score']}")
    axes[1].set_xlabel('BLEU Score')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('BLEU Score Distribution (Explanation Quality)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Trust scores
    axes[2].hist(trust_scores, bins=10, color='mediumpurple', edgecolor='black', alpha=0.7)
    axes[2].axvline(results['trust']['mean_score'], color='red', 
                    linestyle='--', linewidth=2, label=f"Mean: {results['trust']['mean_score']}")
    axes[2].set_xlabel('Trust Score')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Simulated User Trust Score Distribution')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/metrics_overview.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/metrics_overview.png")
    plt.close()

def plot_token_usage(results: Dict[str, Any], output_dir: str = "outputs/evaluation/charts"):
    """
    Plot token usage across queries.
    """
    # Extract token counts
    details = results['evaluation_details']
    token_counts = [d['token_count'] for d in details]
    user_ids = [d['user_id'] for d in details]
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Line plot of token usage
    axes[0].plot(user_ids, token_counts, marker='o', linestyle='-', color='steelblue', alpha=0.7)
    axes[0].axhline(results['token_usage']['mean_tokens'], color='red', 
                    linestyle='--', linewidth=2, label=f"Mean: {results['token_usage']['mean_tokens']} tokens")
    axes[0].fill_between(user_ids, token_counts, alpha=0.3, color='steelblue')
    axes[0].set_xlabel('User ID')
    axes[0].set_ylabel('Token Count')
    axes[0].set_title('Token Usage Per Query')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Histogram
    axes[1].hist(token_counts, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    axes[1].axvline(results['token_usage']['mean_tokens'], color='red', 
                    linestyle='--', linewidth=2, label=f"Mean: {results['token_usage']['mean_tokens']}")
    axes[1].axvline(results['token_usage']['max_tokens'], color='orange', 
                    linestyle='--', linewidth=2, label=f"Max: {results['token_usage']['max_tokens']}")
    axes[1].set_xlabel('Token Count')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Token Usage Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Add summary text
    summary = f"Total Tokens: {results['token_usage']['total_tokens']}\n"
    summary += f"Mean: {results['token_usage']['mean_tokens']}\n"
    summary += f"Max: {results['token_usage']['max_tokens']}"
    axes[1].text(0.7, 0.7, summary, transform=axes[1].transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                verticalalignment='top', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/token_usage.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/token_usage.png")
    plt.close()

def plot_query_type_performance(results: Dict[str, Any], output_dir: str = "outputs/evaluation/charts"):
    """
    Plot performance metrics grouped by query type.
    """
    # Group by query type
    details = results['evaluation_details']
    query_groups = {}
    
    for detail in details:
        query = detail['query']
        if query not in query_groups:
            query_groups[query] = {
                'latencies': [],
                'relevance': [],
                'trust': []
            }
        query_groups[query]['latencies'].append(detail['latency_seconds'])
        query_groups[query]['relevance'].append(detail['relevance_score'])
        query_groups[query]['trust'].append(detail['trust_score'])
    
    # Calculate averages
    query_names = []
    avg_latencies = []
    avg_relevance = []
    
    for query, metrics in query_groups.items():
        # Shorten query names for display
        short_name = query[:30] + "..." if len(query) > 30 else query
        query_names.append(short_name)
        avg_latencies.append(np.mean(metrics['latencies']))
        avg_relevance.append(np.mean(metrics['relevance']))
    
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Average latency by query type
    x_pos = np.arange(len(query_names))
    bars1 = axes[0].bar(x_pos, avg_latencies, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Query Type')
    axes[0].set_ylabel('Average Latency (seconds)')
    axes[0].set_title('Average Latency by Query Type')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(query_names, rotation=45, ha='right')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}s',
                    ha='center', va='bottom', fontsize=8)
    
    # Average relevance by query type
    bars2 = axes[1].bar(x_pos, avg_relevance, color='mediumseagreen', edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Query Type')
    axes[1].set_ylabel('Average Relevance Score')
    axes[1].set_title('Average Relevance Score by Query Type')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(query_names, rotation=45, ha='right')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/query_type_performance.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/query_type_performance.png")
    plt.close()

def plot_correlation_matrix(results: Dict[str, Any], output_dir: str = "outputs/evaluation/charts"):
    """
    Plot correlation matrix between different metrics.
    """
    # Extract data
    details = results['evaluation_details']
    
    latencies = [d['latency_seconds'] for d in details]
    relevance = [d['relevance_score'] for d in details]
    bleu = [d['bleu_score'] if d['bleu_score'] is not None else 0 for d in details]
    trust = [d['trust_score'] for d in details]
    tokens = [d['token_count'] for d in details]
    
    # Create correlation matrix
    data = np.array([latencies, relevance, bleu, trust, tokens])
    correlation = np.corrcoef(data)
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    
    labels = ['Latency', 'Relevance', 'BLEU', 'Trust', 'Tokens']
    im = ax.imshow(correlation, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    
    # Set ticks and labels
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    
    # Rotate the tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add correlation values as text
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax.text(j, i, f'{correlation[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=12)
    
    ax.set_title("Correlation Matrix: Evaluation Metrics", pad=20, fontsize=14, fontweight='bold')
    fig.colorbar(im, ax=ax, label='Correlation Coefficient')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_matrix.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/correlation_matrix.png")
    plt.close()

def plot_performance_summary(results: Dict[str, Any], output_dir: str = "outputs/evaluation/charts"):
    """
    Create a comprehensive summary dashboard.
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Title
    fig.suptitle('Health Coach Evaluation Summary Dashboard', fontsize=16, fontweight='bold')
    
    # 1. Key Metrics Summary (text)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axis('off')
    
    summary_text = f"""
    EVALUATION SUMMARY
    
    Total Evaluations: {results['total_evaluations']}
    
    LATENCY METRICS                    QUALITY METRICS                    TOKEN USAGE
    Mean: {results['latency']['mean_seconds']}s                     Relevance: {results['relevance']['mean_score']}               Mean: {results['token_usage']['mean_tokens']} tokens
    Median: {results['latency']['median_seconds']}s                   BLEU: {results['bleu']['mean_score']}                      Total: {results['token_usage']['total_tokens']} tokens
    P95: {results['latency']['p95_seconds']}s                      Trust: {results['trust']['mean_score']}                     Max: {results['token_usage']['max_tokens']} tokens
    P99: {results['latency']['p99_seconds']}s
    """
    
    ax1.text(0.5, 0.5, summary_text, ha='center', va='center', 
            fontsize=11, family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    # 2. Latency histogram
    ax2 = fig.add_subplot(gs[1, 0])
    latencies = [d['latency_seconds'] for d in results['evaluation_details']]
    ax2.hist(latencies, bins=15, color='skyblue', edgecolor='black', alpha=0.7)
    ax2.axvline(results['latency']['mean_seconds'], color='red', linestyle='--', linewidth=2)
    ax2.set_xlabel('Latency (s)')
    ax2.set_ylabel('Count')
    ax2.set_title('Latency Distribution')
    ax2.grid(True, alpha=0.3)
    
    # 3. Relevance histogram
    ax3 = fig.add_subplot(gs[1, 1])
    relevance = [d['relevance_score'] for d in results['evaluation_details']]
    ax3.hist(relevance, bins=15, color='mediumseagreen', edgecolor='black', alpha=0.7)
    ax3.axvline(results['relevance']['mean_score'], color='red', linestyle='--', linewidth=2)
    ax3.set_xlabel('Relevance Score')
    ax3.set_ylabel('Count')
    ax3.set_title('Relevance Distribution')
    ax3.grid(True, alpha=0.3)
    
    # 4. Token usage
    ax4 = fig.add_subplot(gs[1, 2])
    tokens = [d['token_count'] for d in results['evaluation_details']]
    ax4.hist(tokens, bins=15, color='coral', edgecolor='black', alpha=0.7)
    ax4.axvline(results['token_usage']['mean_tokens'], color='red', linestyle='--', linewidth=2)
    ax4.set_xlabel('Token Count')
    ax4.set_ylabel('Count')
    ax4.set_title('Token Usage')
    ax4.grid(True, alpha=0.3)
    
    # 5. Latency vs Relevance scatter
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.scatter(latencies, relevance, alpha=0.6, color='steelblue', edgecolors='black', s=50)
    ax5.set_xlabel('Latency (s)')
    ax5.set_ylabel('Relevance Score')
    ax5.set_title('Latency vs Relevance')
    ax5.grid(True, alpha=0.3)
    
    # 6. Token count vs Relevance
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.scatter(tokens, relevance, alpha=0.6, color='mediumseagreen', edgecolors='black', s=50)
    ax6.set_xlabel('Token Count')
    ax6.set_ylabel('Relevance Score')
    ax6.set_title('Token Count vs Relevance')
    ax6.grid(True, alpha=0.3)
    
    # 7. Performance over time
    ax7 = fig.add_subplot(gs[2, 2])
    user_ids = [d['user_id'] for d in results['evaluation_details']]
    ax7.plot(user_ids, latencies, marker='o', linestyle='-', color='steelblue', alpha=0.5, label='Latency')
    ax7_twin = ax7.twinx()
    ax7_twin.plot(user_ids, relevance, marker='s', linestyle='-', color='green', alpha=0.5, label='Relevance')
    ax7.set_xlabel('Evaluation #')
    ax7.set_ylabel('Latency (s)', color='steelblue')
    ax7_twin.set_ylabel('Relevance', color='green')
    ax7.set_title('Performance Over Evaluations')
    ax7.grid(True, alpha=0.3)
    
    plt.savefig(f"{output_dir}/performance_summary_dashboard.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/performance_summary_dashboard.png")
    plt.close()

def generate_html_report(results: Dict[str, Any], output_dir: str = "outputs/evaluation/charts"):
    """
    Generate an HTML report with all charts embedded.
    """
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Health Coach Evaluation Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 40px;
                background-color: #f5f5f5;
            }}
            .header {{
                background-color: #2c3e50;
                color: white;
                padding: 30px;
                text-align: center;
                border-radius: 10px;
            }}
            .metrics {{
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 20px;
                margin: 30px 0;
            }}
            .metric-card {{
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .metric-title {{
                font-size: 14px;
                color: #7f8c8d;
                margin-bottom: 10px;
            }}
            .metric-value {{
                font-size: 32px;
                font-weight: bold;
                color: #2c3e50;
            }}
            .chart {{
                background: white;
                padding: 20px;
                margin: 20px 0;
                border-radius: 10px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .chart img {{
                width: 100%;
                height: auto;
            }}
            .footer {{
                text-align: center;
                color: #7f8c8d;
                margin-top: 40px;
                padding: 20px;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>&#127973; Personalized Health Coach</h1>
            <h2>Evaluation Report</h2>
            <p>Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        </div>
        
        <div class="metrics">
            <div class="metric-card">
                <div class="metric-title">Total Evaluations</div>
                <div class="metric-value">{results['total_evaluations']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Mean Latency (P95)</div>
                <div class="metric-value">{results['latency']['p95_seconds']}s</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Avg Relevance Score</div>
                <div class="metric-value">{results['relevance']['mean_score']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">User Trust Score</div>
                <div class="metric-value">{results['trust']['mean_score']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Total Tokens Used</div>
                <div class="metric-value">{results['token_usage']['total_tokens']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Avg Tokens/Query</div>
                <div class="metric-value">{int(results['token_usage']['mean_tokens'])}</div>
            </div>
        </div>
        
        <div class="chart">
            <h3>Performance Summary Dashboard</h3>
            <img src="performance_summary_dashboard.png" alt="Performance Summary">
        </div>
        
        <div class="chart">
            <h3>Latency Analysis</h3>
            <img src="latency_distribution.png" alt="Latency Distribution">
        </div>
        
        <div class="chart">
            <h3>Quality Metrics Overview</h3>
            <img src="metrics_overview.png" alt="Metrics Overview">
        </div>
        
        <div class="chart">
            <h3>Token Usage Analysis</h3>
            <img src="token_usage.png" alt="Token Usage">
        </div>
        
        <div class="chart">
            <h3>Performance by Query Type</h3>
            <img src="query_type_performance.png" alt="Query Performance">
        </div>
        
        <div class="chart">
            <h3>Metric Correlations</h3>
            <img src="correlation_matrix.png" alt="Correlation Matrix">
        </div>
        
        <div class="footer">
            <p><strong>System Configuration:</strong></p>
            <p>Model: Groq LLaMA 3.1 8B Instant | Embeddings: all-MiniLM-L6-v2 | Vector Store: FAISS (CPU)</p>
            <p>Agent Architecture: LangGraph ReAct (Analyzer &#8594; Retriever &#8594; Recommender)</p>
        </div>
    </body>
    </html>
    """
    
    # Write with UTF-8 encoding to handle special characters
    with open(f"{output_dir}/evaluation_report.html", 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"Saved: {output_dir}/evaluation_report.html")
    
def main():
    """
    Main function to generate all visualizations.
    """
    print("="*80)
    print("GENERATING EVALUATION VISUALIZATIONS")
    print("="*80)
    
    # Create output directory
    output_dir = "outputs/evaluation/charts"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput directory: {output_dir}/")

    # Load results
    print("\nLoading evaluation results...")
    results = load_evaluation_results("outputs/evaluation/evaluation_report.json")
    
    if results is None:
        print("Error: Could not load evaluation results. Please run evaluation.py first.")
        return
    
    print(f"Loaded results for {results['total_evaluations']} evaluations")
    
    # Generate all charts
    print("\nGenerating visualizations...")
    
    print("\n1. Performance summary dashboard...")
    plot_performance_summary(results, output_dir)
    
    print("\n2. Latency distribution...")
    plot_latency_distribution(results, output_dir)
    
    print("\n3. Metrics overview...")
    plot_metrics_overview(results, output_dir)
    
    print("\n4. Token usage analysis...")
    plot_token_usage(results, output_dir)
    
    print("\n5. Query type performance...")
    plot_query_type_performance(results, output_dir)
    
    print("\n6. Correlation matrix...")
    plot_correlation_matrix(results, output_dir)
    
    print("\n7. HTML report...")
    generate_html_report(results, output_dir)
    
    print("\n" + "="*80)
    print("VISUALIZATION COMPLETE!")
    print("="*80)
    print(f"\nAll charts saved to: {output_dir}/")
    print(f"Open the HTML report: {output_dir}/evaluation_report.html")
    print("\nGenerated files:")
    print("  - performance_summary_dashboard.png")
    print("  - latency_distribution.png")
    print("  - metrics_overview.png")
    print("  - token_usage.png")
    print("  - query_type_performance.png")
    print("  - correlation_matrix.png")
    print("  - evaluation_report.html")

if __name__ == "__main__":
    main()