# 🚗 Dynamic Pricing Optimizer for Ride-Sharing

**A Data-Driven Revenue Optimization Framework**

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Technical Details](#technical-details)
- [Contributing](#contributing)

## 🎯 Project Overview

This project develops an **intelligent dynamic pricing system** for ride-sharing platforms that maximizes revenue while maintaining customer satisfaction. The system combines machine learning predictions with business logic to provide real-time pricing recommendations.

### Business Problem

Ride-sharing companies lose millions daily due to suboptimal pricing strategies. Current systems are either too simplistic (fixed pricing) or too aggressive (simple surge pricing), leading to:
- Lost revenue opportunities
- Customer dissatisfaction
- Inefficient supply-demand matching

### Our Solution

An intelligent pricing engine that:
- **Predicts** optimal base prices using ML models
- **Adjusts** prices based on real-time factors (demand, weather, time)
- **Optimizes** for maximum revenue using elasticity models
- **Balances** profitability with customer acceptance

## ✨ Key Features

### 1. **Machine Learning Models**
- Multiple models comparison (Linear Regression, Random Forest, XGBoost, LightGBM)
- Feature importance analysis
- SHAP value interpretation
- Hyperparameter tuning

### 2. **Dynamic Pricing Algorithm**
- Real-time price calculation
- Multi-factor optimization (demand, weather, time, location)
- Price elasticity consideration
- Customer acceptance probability estimation

### 3. **Business Analytics**
- ROI calculation
- Revenue impact simulation
- A/B testing framework
- Implementation roadmap

### 4. **Interactive Dashboard**
- Real-time price calculator
- Strategy comparison tool
- Business impact analyzer
- Data exploration interface

## 📁 Project Structure

```
dynamic-pricing-optimizer/
│
├── data/
│   ├── raw/                    # Raw data files
│   └── processed/              # Cleaned and processed data
│
├── notebooks/
│   └── analysis.ipynb          # Main analysis notebook
│
├── src/
│   ├── preprocessing.py        # Data cleaning and feature engineering
│   ├── models.py               # ML model training and evaluation
│   ├── pricing_engine.py       # Dynamic pricing algorithm
│   └── utils.py                # Helper functions
│
├── dashboard/
│   └── app.py                  # Streamlit dashboard
│
├── outputs/
│   ├── figures/                # Visualizations
│   ├── models/                 # Saved models
│   └── reports/                # Generated reports
│
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)
- 4GB RAM minimum
- 2GB free disk space

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/dynamic-pricing-optimizer.git
cd dynamic-pricing-optimizer
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python check_installation.py
```

## 💻 Usage

### 1. Run the Jupyter Notebook Analysis

```bash
jupyter notebook notebooks/analysis.ipynb
```

This notebook contains:
- Complete data analysis pipeline
- Model training and evaluation
- Business insights generation

### 2. Launch Interactive Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard provides:
- **Price Calculator**: Get real-time pricing recommendations
- **Strategy Comparison**: Compare different pricing approaches
- **Business Analysis**: Calculate ROI and financial impact
- **Data Explorer**: Visualize and analyze patterns

### 3. Use Individual Modules

```python
# Import modules
from src.preprocessing import DataPreprocessor
from src.models import PricePredictor
from src.pricing_engine import DynamicPricingEngine

# Preprocess data
preprocessor = DataPreprocessor()
df_clean = preprocessor.run_full_preprocessing(df)

# Train models
predictor = PricePredictor()
X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
predictor.train_all_models(X_train, y_train, X_test, y_test)

# Use pricing engine
engine = DynamicPricingEngine(predictor.best_model)
result = engine.calculate_dynamic_price(
    hour=18, day_of_week=4, weather='Rain',
    distance=5.5, current_demand=150
)
```


## 🔧 Technical Details

### Technologies Used

**Languages & Frameworks:**
- Python 3.9+
- Jupyter Notebook
- Streamlit

**Data Processing:**
- Pandas, NumPy, SciPy

**Machine Learning:**
- Scikit-learn
- XGBoost
- LightGBM
- SHAP (Explainable AI)

**Visualization:**
- Matplotlib
- Seaborn
- Plotly

**Optimization:**
- SciPy optimization
- Custom elasticity models

### Algorithm Overview

```
1. Base Price Prediction (ML Model)
   ↓
2. Demand Multiplier Calculation
   ↓
3. Weather Premium Application
   ↓
4. Time-based Adjustments
   ↓
5. Distance Optimization
   ↓
6. Constraint Application (min/max price)
   ↓
7. Revenue Optimization (elasticity-based)
   ↓
8. Final Price Recommendation
```

### Key Algorithms

1. **Price Prediction**: XGBoost Regression
2. **Optimization**: Scipy minimize_scalar with elasticity constraints
3. **Feature Engineering**: 20+ derived features
4. **Validation**: Time-series cross-validation


## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


## Author

**Joytun Nessa Tonny**

## Acknowledgments

- Dataset: [Uber/Lyft Boston Dataset](https://www.kaggle.com/datasets/brllrb/uber-and-lyft-dataset-boston-ma)

