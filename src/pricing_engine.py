import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from datetime import datetime
import holidays


class DynamicPricingEngine:
    """
    Main dynamic pricing engine that combines ML predictions with
    business logic to determine optimal prices in real-time
    """
    
    def __init__(self, base_model, 
                 demand_threshold_high=100,
                 demand_threshold_low=30,
                 max_surge=2.5,
                 min_multiplier=0.7):
        """
        Initialize the pricing engine
        
        Parameters:
        -----------
        base_model : trained ML model
            Model for base price prediction
        demand_threshold_high : int
            Demand level above which to increase prices
        demand_threshold_low : int
            Demand level below which to decrease prices
        max_surge : float
            Maximum surge multiplier
        min_multiplier : float
            Minimum price multiplier (don't go below this)
        """
        self.model = base_model
        self.demand_high = demand_threshold_high
        self.demand_low = demand_threshold_low
        self.max_surge = max_surge
        self.min_multiplier = min_multiplier
        self.us_holidays = holidays.US()
        
        # Price elasticity by route type
        self.elasticity_map = {
            'short': -1.2,      # < 3 miles
            'medium': -0.8,     # 3-10 miles
            'long': -0.5,       # 10-20 miles
            'airport': -0.3     # > 20 miles or airport routes
        }
    
    def calculate_dynamic_price(self, hour, day_of_week, weather, distance,
                               current_demand, temperature=None, 
                               is_holiday=False, surge_multiplier=1.0):
        """
        THE MAIN PRICING ALGORITHM
        
        Calculate optimal price based on all factors
        
        Parameters:
        -----------
        hour : int
            Hour of day (0-23)
        day_of_week : int
            Day of week (0=Monday, 6=Sunday)
        weather : str
            Weather condition
        distance : float
            Trip distance in miles
        current_demand : int
            Current number of rides/hour
        temperature : float, optional
            Temperature in Fahrenheit
        is_holiday : bool
            Whether it's a holiday
        surge_multiplier : float
            Current surge multiplier (if any)
            
        Returns:
        --------
        dict : Complete pricing recommendation with breakdown
        """
        
        # Step 1: Get base price from ML model
        base_price = self._predict_base_price(
            hour, day_of_week, weather, distance, 
            current_demand, temperature, is_holiday
        )
        
        # Step 2: Calculate demand-based multiplier
        demand_multiplier = self._calculate_demand_multiplier(current_demand)
        
        # Step 3: Weather premium
        weather_multiplier = self._calculate_weather_multiplier(weather)
        
        # Step 4: Time-based adjustments
        time_multiplier = self._calculate_time_multiplier(hour, day_of_week)
        
        # Step 5: Holiday adjustment
        holiday_multiplier = 0.90 if is_holiday else 1.0
        
        # Step 6: Distance-based strategy
        distance_adjustment = self._calculate_distance_adjustment(distance)
        
        # Step 7: Combine all multipliers
        total_multiplier = (demand_multiplier * 
                           weather_multiplier * 
                           time_multiplier * 
                           holiday_multiplier *
                           distance_adjustment)
        
        # Calculate dynamic price
        dynamic_price = base_price * total_multiplier
        
        # Step 8: Apply constraints
        min_price = base_price * self.min_multiplier
        max_price = base_price * self.max_surge
        dynamic_price = np.clip(dynamic_price, min_price, max_price)
        
        # Step 9: Revenue optimization
        route_type = self._classify_route(distance)
        elasticity = self.elasticity_map[route_type]
        
        optimization_result = self._optimize_revenue(
            base_price=base_price,
            current_demand=current_demand,
            elasticity=elasticity,
            min_price=min_price,
            max_price=max_price
        )
        
        # Step 10: Customer acceptance probability
        acceptance_prob = self._estimate_acceptance_probability(
            dynamic_price, base_price, demand_multiplier
        )
        
        # Return comprehensive pricing recommendation
        return {
            'recommended_price': round(dynamic_price, 2),
            'base_price': round(base_price, 2),
            'optimized_price': round(optimization_result['optimal_price'], 2),
            'multipliers': {
                'demand': round(demand_multiplier, 2),
                'weather': round(weather_multiplier, 2),
                'time': round(time_multiplier, 2),
                'holiday': round(holiday_multiplier, 2),
                'distance': round(distance_adjustment, 2),
                'total': round(total_multiplier, 2)
            },
            'expected_demand': int(optimization_result['expected_demand']),
            'expected_revenue': round(optimization_result['expected_revenue'], 2),
            'acceptance_probability': round(acceptance_prob, 2),
            'route_type': route_type,
            'surge_level': self._get_surge_level(total_multiplier),
            'recommendation': self._generate_recommendation(
                dynamic_price, base_price, current_demand, route_type
            )
        }
    
    def _predict_base_price(self, hour, day_of_week, weather, distance,
                           current_demand, temperature, is_holiday):
        """Get base price prediction from ML model"""
        
        # Create feature dict
        features = {
            'hour': hour,
            'day_of_week': day_of_week,
            'distance': distance,
            'is_weekend': 1 if day_of_week >= 5 else 0,
            'is_rush_hour': 1 if hour in [7, 8, 9, 17, 18, 19] else 0,
            'is_night': 1 if (hour >= 22 or hour <= 5) else 0,
            'is_holiday': 1 if is_holiday else 0,
            'weather_severity': self._weather_to_severity(weather),
            'hourly_demand': current_demand,
            'price_per_mile': distance * 2.5  # Rough estimate
        }
        
        # Add temperature if provided
        if temperature is not None:
            features['temperature'] = temperature
        
        # Convert to DataFrame (required for most sklearn models)
        feature_df = pd.DataFrame([features])
        
        # Ensure all model features are present
        for col in self.model.feature_names_in_:
            if col not in feature_df.columns:
                feature_df[col] = 0
        
        # Reorder columns to match model
        feature_df = feature_df[self.model.feature_names_in_]
        
        # Predict
        base_price = self.model.predict(feature_df)[0]
        
        return max(base_price, 3.0)  # Minimum $3
    
    def _calculate_demand_multiplier(self, current_demand):
        """Calculate price multiplier based on demand level"""
        if current_demand > self.demand_high:
            # High demand - progressive surge pricing
            excess_demand = current_demand - self.demand_high
            multiplier = 1 + (excess_demand / self.demand_high) * 0.5
            # Cap at max surge
            return min(multiplier, self.max_surge)
        elif current_demand < self.demand_low:
            # Low demand - slight discount to stimulate demand
            return 0.85
        else:
            # Normal demand
            return 1.0
    
    def _calculate_weather_multiplier(self, weather):
        """Calculate price premium for weather conditions"""
        weather_premiums = {
            'Clear': 1.0,
            'Clouds': 1.05,
            'Rain': 1.15,
            'Drizzle': 1.12,
            'Snow': 1.25,
            'Storm': 1.35,
            'Thunderstorm': 1.35,
            'Mist': 1.08,
            'Fog': 1.10,
            'Haze': 1.05
        }
        return weather_premiums.get(weather, 1.0)
    
    def _calculate_time_multiplier(self, hour, day_of_week):
        """Calculate time-based price adjustments"""
        # Rush hour premium
        if hour in [7, 8, 9, 17, 18, 19]:
            return 1.20
        
        # Late night premium
        elif hour >= 22 or hour <= 5:
            return 1.15
        
        # Friday/Saturday night
        elif day_of_week in [4, 5] and 18 <= hour <= 23:
            return 1.10
        
        # Regular time
        else:
            return 1.0
    
    def _calculate_distance_adjustment(self, distance):
        """
        Adjust pricing based on distance
        Long trips are less price-sensitive
        """
        if distance > 20:  # Airport/long trips
            return 1.05
        elif distance < 2:  # Very short trips
            return 0.95
        else:
            return 1.0
    
    def _weather_to_severity(self, weather):
        """Convert weather condition to severity score"""
        severity_map = {
            'Clear': 1, 'Clouds': 2, 'Rain': 3, 'Drizzle': 3,
            'Snow': 4, 'Mist': 2, 'Fog': 2, 'Haze': 2,
            'Thunderstorm': 5, 'Storm': 5
        }
        return severity_map.get(weather, 2)
    
    def _classify_route(self, distance):
        """Classify route type based on distance"""
        if distance < 3:
            return 'short'
        elif distance < 10:
            return 'medium'
        elif distance < 20:
            return 'long'
        else:
            return 'airport'
    
    def _optimize_revenue(self, base_price, current_demand, elasticity,
                         min_price, max_price, cost_per_ride=5):
        """
        Optimize price for maximum revenue using elasticity
        
        Revenue = Price × Demand(Price) - Cost × Demand(Price)
        where Demand(Price) = base_demand × (1 + elasticity × price_change%)
        """
        
        def negative_profit(price):
            # Calculate demand at this price
            price_change_pct = (price - base_price) / base_price
            demand_change_pct = elasticity * price_change_pct
            expected_demand = current_demand * (1 + demand_change_pct)
            expected_demand = max(0, expected_demand)
            
            # Calculate profit
            revenue = price * expected_demand
            cost = cost_per_ride * expected_demand
            profit = revenue - cost
            
            return -profit  # Negative because we're minimizing
        
        # Find optimal price
        result = minimize_scalar(
            negative_profit,
            bounds=(min_price, max_price),
            method='bounded'
        )
        
        optimal_price = result.x
        
        # Calculate expected demand at optimal price
        price_change_pct = (optimal_price - base_price) / base_price
        demand_change_pct = elasticity * price_change_pct
        expected_demand = current_demand * (1 + demand_change_pct)
        expected_demand = max(0, expected_demand)
        
        expected_revenue = optimal_price * expected_demand
        
        return {
            'optimal_price': optimal_price,
            'expected_demand': expected_demand,
            'expected_revenue': expected_revenue,
            'max_profit': -result.fun
        }
    
    def _estimate_acceptance_probability(self, dynamic_price, base_price,
                                        demand_multiplier):
        """
        Estimate probability that customer accepts the price
        Based on price increase and demand level
        """
        price_increase = (dynamic_price - base_price) / base_price
        
        # Higher demand = higher acceptance
        # Lower price increase = higher acceptance
        if demand_multiplier > 1.5:
            base_acceptance = 0.85
        elif demand_multiplier > 1.2:
            base_acceptance = 0.90
        else:
            base_acceptance = 0.95
        
        # Adjust for price increase
        price_penalty = price_increase * 0.3  # 30% reduction per 100% increase
        acceptance = base_acceptance - price_penalty
        
        return max(0.5, min(1.0, acceptance))
    
    def _get_surge_level(self, multiplier):
        """Categorize surge level for communication"""
        if multiplier >= 2.0:
            return 'Very High'
        elif multiplier >= 1.5:
            return 'High'
        elif multiplier >= 1.2:
            return 'Moderate'
        elif multiplier >= 1.0:
            return 'Normal'
        else:
            return 'Discounted'
    
    def _generate_recommendation(self, dynamic_price, base_price,
                                current_demand, route_type):
        """Generate human-readable recommendation"""
        increase_pct = ((dynamic_price - base_price) / base_price) * 100
        
        if increase_pct > 50:
            return f"High demand detected. Recommend surge pricing (+{increase_pct:.0f}%). Consider alternative transportation if sensitive to price."
        elif increase_pct > 20:
            return f"Moderate surge (+{increase_pct:.0f}%) due to elevated demand. Price should be accepted given current market conditions."
        elif increase_pct > 0:
            return f"Slight premium (+{increase_pct:.0f}%) applied. Fair price for current conditions."
        else:
            return f"Standard or discounted pricing. Good time to ride!"


class PricingSimulator:
    """
    Simulate different pricing strategies and compare results
    """
    
    def __init__(self, pricing_engine):
        """
        Initialize simulator with a pricing engine
        
        Parameters:
        -----------
        pricing_engine : DynamicPricingEngine
            The pricing engine to use
        """
        self.engine = pricing_engine
    
    def simulate_strategy(self, df, strategy='dynamic'):
        """
        Simulate a pricing strategy over historical data
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Historical ride data
        strategy : str
            'dynamic', 'fixed', or 'simple_surge'
            
        Returns:
        --------
        pandas.DataFrame
            Results with revenue estimates
        """
        results = []
        
        for idx, row in df.iterrows():
            if strategy == 'dynamic':
                # Use our dynamic pricing engine
                price_info = self.engine.calculate_dynamic_price(
                    hour=row['hour'],
                    day_of_week=row['day_of_week'],
                    weather=row.get('weather', 'Clear'),
                    distance=row['distance'],
                    current_demand=row.get('hourly_demand', 50),
                    is_holiday=row.get('is_holiday', False)
                )
                price = price_info['recommended_price']
                demand_factor = price_info['acceptance_probability']
                
            elif strategy == 'fixed':
                # Fixed pricing (baseline)
                price = row['price']
                demand_factor = 1.0
                
            elif strategy == 'simple_surge':
                # Simple surge (2x when busy)
                base_price = row['price']
                if row.get('hourly_demand', 50) > 100:
                    price = base_price * 2.0
                    demand_factor = 0.90  # Some customer drop-off
                else:
                    price = base_price
                    demand_factor = 1.0
            
            results.append({
                'strategy': strategy,
                'original_price': row['price'],
                'recommended_price': price,
                'demand_factor': demand_factor,
                'revenue': price * demand_factor,
                'original_revenue': row['price']
            })
        
        return pd.DataFrame(results)
    
    def compare_strategies(self, df, sample_size=1000):
        """
        Compare multiple pricing strategies
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Historical data
        sample_size : int
            Number of rides to simulate
            
        Returns:
        --------
        pandas.DataFrame
            Comparison results
        """
        # Sample data
        df_sample = df.sample(min(sample_size, len(df)))
        
        strategies = ['fixed', 'simple_surge', 'dynamic']
        all_results = []
        
        for strategy in strategies:
            print(f"Simulating {strategy} strategy...")
            results = self.simulate_strategy(df_sample, strategy)
            all_results.append(results)
        
        # Combine results
        comparison_df = pd.concat(all_results)
        
        # Calculate aggregate metrics
        summary = comparison_df.groupby('strategy').agg({
            'revenue': 'sum',
            'original_revenue': 'sum'
        }).reset_index()
        
        summary['revenue_increase'] = (
            (summary['revenue'] - summary['original_revenue']) / 
            summary['original_revenue'] * 100
        )
        
        summary['total_revenue'] = summary['revenue']
        
        return summary


# Example usage and testing
if __name__ == "__main__":
    print("Dynamic Pricing Engine Module")
    print("\nThis module contains the core pricing algorithm.")
    print("Import and use with a trained ML model:")
    print("\n  from pricing_engine import DynamicPricingEngine")
    print("  engine = DynamicPricingEngine(trained_model)")
    print("  result = engine.calculate_dynamic_price(...)")