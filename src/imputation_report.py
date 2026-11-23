import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import pi
from src.model_taxonomy import get_model_category, get_short_model_name

def generate_comprehensive_report(all_results_df, base_out_dir):
    """
    Generates a comprehensive imputation report grouping models by taxonomy categories.
    """
    reports_dir = os.path.join(base_out_dir, 'reports')
    plots_dir = os.path.join(base_out_dir, 'plots')
    
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(os.path.join(plots_dir, 'by_category'), exist_ok=True)
    os.makedirs(os.path.join(plots_dir, 'by_mechanism'), exist_ok=True)
    os.makedirs(os.path.join(plots_dir, 'summary'), exist_ok=True)
    
    # 1. Apply Taxonomy
    all_results_df['Taxonomy_Category'] = all_results_df.apply(
        lambda row: get_model_category(row['Model'], row['Category']), axis=1
    )
    all_results_df['Short_Model'] = all_results_df['Model'].apply(get_short_model_name)
    
    # 2. Category Summary Table
    metrics = ['MSE', 'MAE', 'NRMSE_Missing', 'Wasserstein_Dist', 'aCC', 'R2_Score']
    available_metrics = [m for m in metrics if m in all_results_df.columns]
    
    cat_summary = all_results_df.groupby(['Taxonomy_Category', 'Mechanism'])[available_metrics].mean().reset_index()
    cat_summary.to_csv(os.path.join(reports_dir, 'category_summary.csv'), index=False)
    
    # 3. Overall Model Ranking (Mean across all datasets and mechanisms)
    model_summary = all_results_df.groupby(['Taxonomy_Category', 'Model'])[available_metrics].mean().reset_index()
    model_summary.to_csv(os.path.join(reports_dir, 'ranking_table.csv'), index=False)
    
    # 4. Generate Plots
    sns.set_theme(style="whitegrid")
    
    primary_metric = 'NRMSE_Missing' if 'NRMSE_Missing' in available_metrics else available_metrics[0]
    
    # Plot 1: Category Boxplots for primary metric
    plt.figure(figsize=(14, 8))
    sns.boxplot(data=all_results_df, x='Taxonomy_Category', y=primary_metric, hue='Mechanism', showfliers=False)
    plt.title(f'Performance Distribution by Category ({primary_metric})', fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel(f'{primary_metric} (Lower is Better)')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'summary', 'category_boxplot.png'), dpi=300)
    plt.close()
    
    # Plot 2: Best of Category
    best_models = []
    for cat in all_results_df['Taxonomy_Category'].unique():
        cat_data = all_results_df[all_results_df['Taxonomy_Category'] == cat]
        best_model = cat_data.groupby('Model')[primary_metric].mean().idxmin()
        best_models.append(best_model)
        
    best_df = all_results_df[all_results_df['Model'].isin(best_models)]
    
    plt.figure(figsize=(12, 8))
    sns.barplot(data=best_df, y='Model', x=primary_metric, hue='Mechanism', orient='h')
    plt.title(f'Best Model in Each Category ({primary_metric})', fontsize=16, fontweight='bold')
    plt.xlabel(f'{primary_metric} (Lower is Better)')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'summary', 'best_of_category.png'), dpi=300)
    plt.close()
    
    # Plot 3: Time vs Accuracy for best models
    if 'Time (s)' in all_results_df.columns:
        summary_perf = best_df.groupby(['Model', 'Taxonomy_Category']).agg({primary_metric: 'mean', 'Time (s)': 'mean'}).reset_index()
        plt.figure(figsize=(12, 8))
        sns.scatterplot(data=summary_perf, x='Time (s)', y=primary_metric, hue='Taxonomy_Category', s=150, alpha=0.8)
        
        for i in range(summary_perf.shape[0]):
            plt.text(summary_perf['Time (s)'].iloc[i], summary_perf[primary_metric].iloc[i], 
                     summary_perf['Model'].iloc[i], fontsize=9)
            
        plt.title('Time vs Accuracy Trade-off (Best Models)', fontsize=16, fontweight='bold')
        plt.xlabel('Execution Time (s) [Log Scale]')
        plt.ylabel(f'Mean {primary_metric}')
        plt.xscale('log')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'summary', 'time_vs_accuracy_best.png'), dpi=300)
        plt.close()
        
    # Plot 4: By Category Deep Dives
    for cat in all_results_df['Taxonomy_Category'].unique():
        cat_data = all_results_df[all_results_df['Taxonomy_Category'] == cat]
        
        # Select top 15 models in this category to avoid clutter
        top_models = cat_data.groupby('Model')[primary_metric].mean().sort_values().head(15).index
        cat_top_data = cat_data[cat_data['Model'].isin(top_models)]
        
        plt.figure(figsize=(14, 8))
        sns.boxplot(data=cat_top_data, y='Model', x=primary_metric, hue='Mechanism', orient='h', showfliers=False)
        plt.title(f'Top Models in {cat} ({primary_metric})', fontsize=16, fontweight='bold')
        plt.xlabel(f'{primary_metric} (Lower is Better)')
        plt.tight_layout()
        
        safe_cat_name = cat.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')
        plt.savefig(os.path.join(plots_dir, 'by_category', f'{safe_cat_name}_top15.png'), dpi=300)
        plt.close()

    print(f"[SUCCESS] Comprehensive report and grouped plots generated in {base_out_dir}")
