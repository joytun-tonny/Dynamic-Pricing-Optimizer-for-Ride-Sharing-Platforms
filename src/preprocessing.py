import pandas as pd
import numpy as np
import holidays
from sklearn.preprocessing import LabelEncoder, StandardScaler
from datetime import datetime

class DataPreprocessor:
    """
    Main class for data preprocessing and feature engineering
    """
    
    def __init__(self):
        """Initialize the preprocessor with default parameters"""
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.us_holidays = holidays.US()
        
    def clean_data(self, df):
        """
        Clean the dataset by removing invalid values and outliers
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Raw dataframe
            
        Returns:
        --------
        pandas.DataFrame
            Cleaned dataframe
        """
        print("Starting data cleaning...")
        df_clean = df.copy()
        initial_rows = len(df_clean)
        
        # 1. Remove rows with missing target variable
        df_clean = df_clean.dropna(subset=['price'])
        print(f"  Removed {initial_rows - len(df_clean)} rows with missing price")
        
        # 2. Remove unrealistic values
        df_clean = df_clean[df_clean['price'] > 0]
        df_clean = df_clean[df_clean['distance'] > 0]
        
        # 3. Remove outliers using percentile method
        for column in ['price', 'distance']:
            if column in df_clean.columns:
                Q1 = df_clean[column].quantile(0.01)
                Q3 = df_clean[column].quantile(0.99)
                initial = len(df_clean)
                df_clean = df_clean[(df_clean[column] >= Q1) & (df_clean[column] <= Q3)]
                print(f"  {column}: Removed {initial - len(df_clean)} outliers")
        
        # 4. Handle missing values in other columns
        if 'temperature' in df_clean.columns:
            df_clean['temperature'].fillna(df_clean['temperature'].median(), inplace=True)
        
        if 'surge_multiplier' in df_clean.columns:
            df_clean['surge_multiplier'].fillna(1.0, inplace=True)
        
        if 'weather' in df_clean.columns:
            df_clean['weather'].fillna('Clear', inplace=True)
        
        # 5. Convert datetime
        if 'timestamp' in df_clean.columns:
            df_clean['datetime'] = pd.to_datetime(df_clean['timestamp'], unit='s')
        elif 'datetime' in df_clean.columns:
            df_clean['datetime'] = pd.to_datetime(df_clean['datetime'])
        
        print(f"✅ Cleaning complete: {len(df_clean)} rows remaining")
        return df_clean
    
    def create_time_features(self, df):
        """
        Create time-based features from datetime column
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Dataframe with datetime column
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with additional time features
        """
        df = df.copy()
        
        # Extract basic time features
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month'] = df['datetime'].dt.month
        df['day'] = df['datetime'].dt.day
        df['year'] = df['datetime'].dt.year
        
        # Weekend indicator
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Rush hour (7-9 AM, 5-7 PM)
        df['is_rush_hour'] = df['hour'].apply(
            lambda x: 1 if x in [7, 8, 9, 17, 18, 19] else 0
        )
        
        # Night rides (10 PM - 6 AM)
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
        
        # Time of day categories
        df['time_of_day'] = df['hour'].apply(self._get_time_of_day)
        
        # Holiday indicator
        df['is_holiday'] = df['datetime'].dt.date.apply(
            lambda x: 1 if x in self.us_holidays else 0
        )
        
        # Day of month groups (early, mid, late)
        df['day_group'] = pd.cut(df['day'], bins=[0, 10, 20, 31], 
                                  labels=['Early', 'Mid', 'Late'])
        
        print(f"✅ Created {7} time-based features")
        return df
    
    def _get_time_of_day(self, hour):
        """Helper function to categorize hour into time of day"""
        if 6 <= hour < 12:
            return 'Morning'
        elif 12 <= hour < 18:
            return 'Afternoon'
        elif 18 <= hour < 22:
            return 'Evening'
        else:
            return 'Night'
    
    def create_price_features(self, df):
        """
        Create price-related features
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Dataframe with price and distance columns
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with additional price features
        """
        df = df.copy()
        
        # Price per mile
        df['price_per_mile'] = df['price'] / df['distance']
        df['price_per_mile'] = df['price_per_mile'].replace([np.inf, -np.inf], np.nan)
        df['price_per_mile'].fillna(df['price_per_mile'].median(), inplace=True)
        
        # Log transformations (for skewed data)
        df['log_price'] = np.log1p(df['price'])
        df['log_distance'] = np.log1p(df['distance'])
        
        # Distance categories
        df['distance_category'] = pd.cut(
            df['distance'],
            bins=[0, 2, 5, 10, 20, 100],
            labels=['Very Short', 'Short', 'Medium', 'Long', 'Very Long']
        )
        
        # Price categories
        df['price_category'] = pd.cut(
            df['price'],
            bins=[0, 10, 20, 30, 50, 1000],
            labels=['Budget', 'Standard', 'Premium', 'Luxury', 'VIP']
        )
        
        print(f"✅ Created price-related features")
        return df
    
    def create_weather_features(self, df):
        """
        Create weather-related features
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Dataframe with weather column
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with weather features
        """
        if 'weather' not in df.columns:
            print("⚠️ No weather column found, skipping weather features")
            return df
        
        df = df.copy()
        
        # Weather severity mapping
        weather_severity_map = {
            'Clear': 1,
            'Clouds': 2,
            'Rain': 3,
            'Drizzle': 3,
            'Snow': 4,
            'Mist': 2,
            'Fog': 2,
            'Haze': 2,
            'Thunderstorm': 5,
            'Storm': 5
        }
        
        df['weather_severity'] = df['weather'].map(weather_severity_map)
        df['weather_severity'].fillna(2, inplace=True)  # Default to Clouds
        
        # Bad weather indicator
        df['is_bad_weather'] = (df['weather_severity'] >= 3).astype(int)
        
        print(f"✅ Created weather features")
        return df
    
    def create_demand_features(self, df):
        """
        Create demand-related features
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Dataframe with hour and location data
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with demand features
        """
        df = df.copy()
        
        # Hourly demand
        hourly_demand = df.groupby('hour').size().reset_index(name='hourly_demand')
        df = df.merge(hourly_demand, on='hour', how='left')
        
        # Location demand (if source exists)
        if 'source' in df.columns:
            location_demand = df.groupby('source').size().reset_index(name='location_demand')
            df = df.merge(location_demand, on='source', how='left')
        
        # Hour + Day of Week demand
        df['hour_dow'] = df['hour'].astype(str) + '_' + df['day_of_week'].astype(str)
        hour_dow_demand = df.groupby('hour_dow').size().reset_index(name='hour_dow_demand')
        df = df.merge(hour_dow_demand, on='hour_dow', how='left')
        
        print(f"✅ Created demand features")
        return df
    
    def create_route_features(self, df):
        """
        Create route-specific features
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Dataframe with source and destination columns
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with route features
        """
        if 'source' not in df.columns or 'destination' not in df.columns:
            print("⚠️ No route columns found, skipping route features")
            return df
        
        df = df.copy()
        
        # Create route identifier
        df['route'] = df['source'] + '_to_' + df['destination']
        
        # Average price by route
        route_avg = df.groupby('route')['price'].mean().reset_index(name='route_avg_price')
        df = df.merge(route_avg, on='route', how='left')
        
        # Price deviation from route average
        df['price_deviation'] = (
            (df['price'] - df['route_avg_price']) / df['route_avg_price']
        )
        df['price_deviation'].fillna(0, inplace=True)
        
        # Route popularity
        route_count = df.groupby('route').size().reset_index(name='route_popularity')
        df = df.merge(route_count, on='route', how='left')
        
        # Is popular route
        df['is_popular_route'] = (df['route_popularity'] > df['route_popularity'].median()).astype(int)
        
        print(f"✅ Created route features")
        return df
    
    def encode_categorical_features(self, df, categorical_columns=None):
        """
        Encode categorical features
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Dataframe with categorical columns
        categorical_columns : list, optional
            List of columns to encode
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with encoded features
        """
        if categorical_columns is None:
            # Auto-detect categorical columns
            categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
            # Exclude certain columns
            # price_category is binned from the target (price), so it must not become a feature
            exclude = ['id', 'datetime', 'route', 'price_category']
            categorical_columns = [col for col in categorical_columns if col not in exclude]
        
        df = df.copy()
        
        for col in categorical_columns:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col].astype(str))
                print(f"  Encoded {col}")
        
        print(f"✅ Encoded {len(categorical_columns)} categorical features")
        return df
    
    def run_full_preprocessing(self, df):
        """
        Run complete preprocessing pipeline
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Raw dataframe
            
        Returns:
        --------
        pandas.DataFrame
            Fully preprocessed dataframe
        """
        print("="*80)
        print("RUNNING FULL PREPROCESSING PIPELINE")
        print("="*80)
        
        # 1. Clean data
        df = self.clean_data(df)
        
        # 2. Create time features
        if 'datetime' in df.columns or 'timestamp' in df.columns:
            df = self.create_time_features(df)
        
        # 3. Create price features
        if 'price' in df.columns and 'distance' in df.columns:
            df = self.create_price_features(df)
        
        # 4. Create weather features
        if 'weather' in df.columns:
            df = self.create_weather_features(df)
        
        # 5. Create demand features
        df = self.create_demand_features(df)
        
        # 6. Create route features
        if 'source' in df.columns and 'destination' in df.columns:
            df = self.create_route_features(df)
        
        # 7. Encode categorical features
        df = self.encode_categorical_features(df)
        
        print("="*80)
        print(f"✅ PREPROCESSING COMPLETE")
        print(f"Final shape: {df.shape}")
        print(f"Total features: {len(df.columns)}")
        print("="*80)
        
        return df


def prepare_features_for_modeling(df, target_column='price'):
    """
    Prepare features for machine learning models
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Preprocessed dataframe
    target_column : str
        Name of target variable
        
    Returns:
    --------
    X : pandas.DataFrame
        Feature matrix
    y : pandas.Series
        Target variable
    feature_names : list
        List of feature names used
    """
    # Define features to use
    numerical_features = [
        'distance', 'hour', 'day_of_week', 'month',
        'is_weekend', 'is_rush_hour', 'is_night', 'is_holiday',
        # price_per_mile is left out: it is computed from the target (price)
        'hourly_demand', 'weather_severity'
    ]
    
    # Add encoded categorical features
    encoded_features = [col for col in df.columns if col.endswith('_encoded')]
    
    # Combine all features
    feature_names = numerical_features + encoded_features
    
    # Filter to existing columns
    feature_names = [col for col in feature_names if col in df.columns]
    
    # Create feature matrix
    X = df[feature_names].copy()
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Target variable
    y = df[target_column].copy()
    
    print(f"Prepared {len(feature_names)} features for modeling")
    print(f"Features: {feature_names}")
    
    return X, y, feature_names


# Example usage
if __name__ == "__main__":
    # Example usage
    print("Data Preprocessing Module")
    print("Import this module to use preprocessing functions")
    print("\nExample:")
    print("  from preprocessing import DataPreprocessor")
    print("  preprocessor = DataPreprocessor()")
    print("  df_clean = preprocessor.run_full_preprocessing(df)")