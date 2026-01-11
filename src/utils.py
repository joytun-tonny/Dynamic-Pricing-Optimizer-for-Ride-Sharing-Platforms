import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from datetime import datetime


def load_data(filepath, nrows=None):
    """
    Load data from CSV file
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file
    nrows : int, optional
        Number of rows to load
        
    Returns:
    --------
    pandas.DataFrame
    """
    print(f"Loading data from {filepath}...")
    
    try:
        df = pd.read_csv(filepath, nrows=nrows)
        print(f"✅ Loaded {len(df):,} rows and {len(df.columns)} columns")
        return df
    except FileNotFoundError:
        print(f"❌ Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        return None


def save_data(df, filepath, index=False):
    """Save DataFrame to CSV"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=index)
    print(f"✅ Data saved to {filepath}")


def calculate_business_metrics(df, revenue_increase_pct=10):
    """
    Calculate business impact metrics
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with price information
    revenue_increase_pct : float
        Expected revenue increase percentage
        
    Returns:
    --------
    dict : Business metrics
    """
    # Current metrics
    total_rides = len(df)
    avg_price = df['price'].mean()
    current_revenue = total_rides * avg_price
    
    # Projected metrics
    new_revenue = current_revenue * (1 + revenue_increase_pct/100)
    additional_revenue = new_revenue - current_revenue
    
    # Costs
    development_cost = 50000  # One-time
    annual_maintenance = 10000
    cloud_costs = 5000  # Annual
    annual_cost = annual_maintenance + cloud_costs
    
    # ROI calculations
    net_benefit = additional_revenue - annual_cost
    roi = (net_benefit / development_cost) * 100
    payback_period = development_cost / additional_revenue
    
    return {
        'total_rides': total_rides,
        'avg_price': avg_price,
        'current_revenue': current_revenue,
        'projected_revenue': new_revenue,
        'additional_revenue': additional_revenue,
        'revenue_increase_pct': revenue_increase_pct,
        'development_cost': development_cost,
        'annual_cost': annual_cost,
        'net_annual_benefit': net_benefit,
        'roi_percentage': roi,
        'payback_months': payback_period * 12
    }


def print_business_impact(metrics):
    """Print formatted business impact report"""
    print("\n" + "="*80)
    print(" " * 25 + "BUSINESS IMPACT ANALYSIS")
    print("="*80)
    
    print(f"\n📊 CURRENT STATE:")
    print(f"   Total Rides: {metrics['total_rides']:,}")
    print(f"   Average Price: ${metrics['avg_price']:.2f}")
    print(f"   Current Annual Revenue: ${metrics['current_revenue']:,.2f}")
    
    print(f"\n🎯 PROJECTED STATE:")
    print(f"   Projected Annual Revenue: ${metrics['projected_revenue']:,.2f}")
    print(f"   Revenue Increase: ${metrics['additional_revenue']:,.2f} (+{metrics['revenue_increase_pct']:.1f}%)")
    
    print(f"\n💰 INVESTMENT:")
    print(f"   One-time Development: ${metrics['development_cost']:,.2f}")
    print(f"   Annual Operating Costs: ${metrics['annual_cost']:,.2f}")
    
    print(f"\n📈 RETURNS:")
    print(f"   Net Annual Benefit: ${metrics['net_annual_benefit']:,.2f}")
    print(f"   ROI: {metrics['roi_percentage']:.0f}%")
    print(f"   Payback Period: {metrics['payback_months']:.1f} months")
    
    print("="*80 + "\n")


def create_summary_dashboard(df, save_path=None):
    """
    Create a comprehensive summary dashboard
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset to visualize
    save_path : str, optional
        Path to save the figure
    """
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=(
            'Price Distribution',
            'Hourly Demand Pattern',
            'Price by Day of Week',
            'Distance vs Price',
            'Weather Impact',
            'Revenue by Hour'
        ),
        specs=[
            [{"type": "histogram"}, {"type": "scatter"}, {"type": "bar"}],
            [{"type": "scatter"}, {"type": "bar"}, {"type": "bar"}]
        ]
    )
    
    # 1. Price distribution
    fig.add_trace(
        go.Histogram(x=df['price'], name='Price', nbinsx=50),
        row=1, col=1
    )
    
    # 2. Hourly demand
    hourly = df.groupby('hour').size()
    fig.add_trace(
        go.Scatter(x=hourly.index, y=hourly.values, mode='lines+markers', name='Demand'),
        row=1, col=2
    )
    
    # 3. Price by day of week
    dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    dow_price = df.groupby('day_of_week')['price'].mean()
    fig.add_trace(
        go.Bar(x=[dow_names[i] for i in dow_price.index], y=dow_price.values, name='Avg Price'),
        row=1, col=3
    )
    
    # 4. Distance vs Price
    sample = df.sample(min(1000, len(df)))
    fig.add_trace(
        go.Scatter(x=sample['distance'], y=sample['price'], mode='markers', 
                  name='Trips', opacity=0.5),
        row=2, col=1
    )
    
    # 5. Weather impact
    if 'weather' in df.columns:
        weather_price = df.groupby('weather')['price'].mean().sort_values(ascending=False)
        fig.add_trace(
            go.Bar(x=weather_price.index, y=weather_price.values, name='Avg Price'),
            row=2, col=2
        )
    
    # 6. Revenue by hour
    hourly_revenue = df.groupby('hour')['price'].sum()
    fig.add_trace(
        go.Bar(x=hourly_revenue.index, y=hourly_revenue.values, name='Revenue'),
        row=2, col=3
    )
    
    fig.update_layout(
        height=800,
        showlegend=False,
        title_text="Dynamic Pricing Analysis Dashboard",
        title_font_size=20
    )
    
    if save_path:
        fig.write_html(save_path)
        print(f"✅ Dashboard saved to {save_path}")
    
    fig.show()


def plot_model_residuals(y_true, y_pred, save_path=None):
    """
    Plot residual analysis for model evaluation
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    save_path : str, optional
        Path to save figure
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Residuals vs Predicted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.5, s=10)
    axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[0, 0].set_xlabel('Predicted Values')
    axes[0, 0].set_ylabel('Residuals')
    axes[0, 0].set_title('Residuals vs Predicted Values', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Histogram of residuals
    axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('Residuals')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Residuals', fontweight='bold')
    axes[0, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Actual vs Predicted
    axes[1, 1].scatter(y_true, y_pred, alpha=0.5, s=10)
    axes[1, 1].plot([y_true.min(), y_true.max()], 
                   [y_true.min(), y_true.max()],
                   'r--', linewidth=2, label='Perfect Prediction')
    axes[1, 1].set_xlabel('Actual Values')
    axes[1, 1].set_ylabel('Predicted Values')
    axes[1, 1].set_title('Actual vs Predicted', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved to {save_path}")
    
    plt.show()


def create_pricing_heatmap(df, save_path=None):
    """
    Create heatmap showing average price by hour and day of week
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with price, hour, day_of_week
    save_path : str, optional
        Path to save figure
    """
    # Create pivot table
    pivot = df.pivot_table(
        values='price',
        index='hour',
        columns='day_of_week',
        aggfunc='mean'
    )
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Plot heatmap
    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='YlOrRd',
                cbar_kws={'label': 'Average Price ($)'})
    
    # Labels
    plt.xlabel('Day of Week')
    plt.ylabel('Hour of Day')
    plt.title('Average Price Heatmap: Hour vs Day of Week', 
              fontsize=14, fontweight='bold', pad=20)
    
    # Day names
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    plt.xticks(np.arange(7) + 0.5, day_names)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Heatmap saved to {save_path}")
    
    plt.show()


def generate_executive_summary(metrics, model_metrics, insights):
    """
    Generate an executive summary report
    
    Parameters:
    -----------
    metrics : dict
        Business metrics
    model_metrics : dict
        Model performance metrics
    insights : list
        List of key insights
        
    Returns:
    --------
    str : Formatted executive summary
    """
    summary = f"""
{'='*80}
                        EXECUTIVE SUMMARY
                 Dynamic Pricing Optimizer for Ride-Sharing
{'='*80}

📊 BUSINESS OPPORTUNITY
─────────────────────────────────────────────────────────────────────────────
Current Annual Revenue:     ${metrics['current_revenue']:,.0f}
Projected Annual Revenue:   ${metrics['projected_revenue']:,.0f}
Additional Revenue:         ${metrics['additional_revenue']:,.0f} (+{metrics['revenue_increase_pct']:.1f}%)

💰 FINANCIAL ANALYSIS
─────────────────────────────────────────────────────────────────────────────
Development Investment:     ${metrics['development_cost']:,.0f}
Annual Operating Cost:      ${metrics['annual_cost']:,.0f}
Net Annual Benefit:         ${metrics['net_annual_benefit']:,.0f}
Return on Investment:       {metrics['roi_percentage']:.0f}%
Payback Period:             {metrics['payback_months']:.1f} months

🎯 MODEL PERFORMANCE
─────────────────────────────────────────────────────────────────────────────
R² Score:                   {model_metrics.get('r2', 0):.4f}
RMSE:                       ${model_metrics.get('rmse', 0):.2f}
MAE:                        ${model_metrics.get('mae', 0):.2f}
Prediction Accuracy:        {(1 - model_metrics.get('mae', 0)/metrics['avg_price'])*100:.1f}%

🔍 KEY INSIGHTS
─────────────────────────────────────────────────────────────────────────────
"""
    
    for i, insight in enumerate(insights, 1):
        summary += f"{i}. {insight}\n"
    
    summary += f"""
✅ RECOMMENDATION
─────────────────────────────────────────────────────────────────────────────
Implement dynamic pricing system with 3-phase rollout:
  • Phase 1 (Months 1-3): Pilot with 10% of rides
  • Phase 2 (Months 4-6): Expand to 50% of rides
  • Phase 3 (Months 7-8): Full rollout (100% of rides)

Expected Outcome: {metrics['revenue_increase_pct']:.0f}% revenue increase with maintained customer satisfaction
Risk Level: LOW (gradual rollout, price caps, continuous monitoring)

{'='*80}
"""
    
    return summary


def create_project_structure(base_path='.'):
    """
    Create the project directory structure
    
    Parameters:
    -----------
    base_path : str
        Base path for project
    """
    directories = [
        'data/raw',
        'data/processed',
        'notebooks',
        'src',
        'outputs/figures',
        'outputs/models',
        'outputs/reports',
        'dashboard',
        'presentation'
    ]
    
    for directory in directories:
        path = os.path.join(base_path, directory)
        os.makedirs(path, exist_ok=True)
    
    print("✅ Project structure created:")
    for directory in directories:
        print(f"   {directory}/")


def export_results_to_excel(dataframes_dict, filepath):
    """
    Export multiple DataFrames to Excel with different sheets
    
    Parameters:
    -----------
    dataframes_dict : dict
        Dictionary of {sheet_name: dataframe}
    filepath : str
        Path to save Excel file
    """
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        for sheet_name, df in dataframes_dict.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    
    print(f"✅ Results exported to {filepath}")


def calculate_price_elasticity(df, price_bins=20):
    """
    Calculate price elasticity of demand
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with price column
    price_bins : int
        Number of price bins
        
    Returns:
    --------
    float : Elasticity estimate
    """
    # Create price bins
    df['price_bin'] = pd.cut(df['price'], bins=price_bins)
    
    # Calculate demand at each price point
    elasticity_data = df.groupby('price_bin').agg({
        'price': 'mean',
        'price_bin': 'size'
    }).rename(columns={'price_bin': 'demand'})
    
    elasticity_data = elasticity_data.dropna()
    
    # Calculate elasticity (% change in demand / % change in price)
    prices = elasticity_data['price'].values
    demands = elasticity_data['demand'].values
    
    # Simple elasticity calculation
    if len(prices) > 1:
        price_changes = np.diff(prices) / prices[:-1]
        demand_changes = np.diff(demands) / demands[:-1]
        
        # Avoid division by zero
        valid_idx = price_changes != 0
        if valid_idx.any():
            elasticities = demand_changes[valid_idx] / price_changes[valid_idx]
            avg_elasticity = np.median(elasticities)
            return avg_elasticity
    
    return -1.0  # Default elasticity


def format_currency(value):
    """Format number as currency"""
    return f"${value:,.2f}"


def format_percentage(value):
    """Format number as percentage"""
    return f"{value:.1f}%"


def format_large_number(value):
    """Format large numbers with K, M, B suffixes"""
    if abs(value) >= 1e9:
        return f"${value/1e9:.1f}B"
    elif abs(value) >= 1e6:
        return f"${value/1e6:.1f}M"
    elif abs(value) >= 1e3:
        return f"${value/1e3:.1f}K"
    else:
        return f"${value:.0f}"


# Example usage
if __name__ == "__main__":
    print("Utility Functions Module")
    print("This module provides helper functions for the project.")
    print("\nAvailable functions:")
    print("  - load_data()")
    print("  - calculate_business_metrics()")
    print("  - create_summary_dashboard()")
    print("  - plot_model_residuals()")
    print("  - generate_executive_summary()")
    print("  - and more...")