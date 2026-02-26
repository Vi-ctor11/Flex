"""
Regional Disease Surveillance Model - Simplified Version
Uses Random Forest + Statistical methods (no deep learning required)
Requirements: pip install pandas numpy scikit-learn flask joblib
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, classification_report
import joblib
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class RegionalDiseaseModel:
    """
    Simplified disease surveillance model using Random Forest.
    Predicts case counts and classifies disease type based on
    temporal patterns, environmental factors, and spatial neighbors.
    """
    
    def __init__(self, region_id):
        self.region_id = region_id
        self.case_predictor = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        self.disease_classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = None
        
    def engineer_features(self, df, neighbor_cases=None):
        """
        Create features from raw data.
        Input: DataFrame with columns [date, cases, temp, humidity, rainfall, disease_type]
        Output: Feature matrix X, target vectors y_cases, y_disease
        """
        df = df.copy().sort_values('date')
        
        # === TEMPORAL FEATURES ===
        # Lag features (past case counts)
        for lag in [1, 3, 7, 14]:
            df[f'cases_lag_{lag}'] = df['cases'].shift(lag)
        
        # Rolling statistics
        df['cases_ma_7'] = df['cases'].shift(1).rolling(7).mean()
        df['cases_ma_14'] = df['cases'].shift(1).rolling(14).mean()
        df['cases_std_7'] = df['cases'].shift(1).rolling(7).std()
        
        # Growth rates
        df['growth_rate_7d'] = (df['cases'] - df['cases_lag_7']) / (df['cases_lag_7'] + 1)
        
        # Time-based features
        df['dayofyear'] = pd.to_datetime(df['date']).dt.dayofyear
        df['month'] = pd.to_datetime(df['date']).dt.month
        df['is_weekend'] = pd.to_datetime(df['date']).dt.weekday >= 5
        
        # Seasonality (cyclical encoding)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # === ENVIRONMENTAL FEATURES ===
        # Weather anomalies (deviation from historical mean)
        df['temp_anomaly'] = df['temp'] - df['temp'].rolling(30).mean()
        df['humidity_x_temp'] = df['humidity'] * df['temp']  # Heat index proxy
        
        # Vector breeding score (mosquitoes love warm+wet)
        df['vector_score'] = (df['temp'] * df['rainfall'] * df['humidity']) / 1000
        
        # === SPATIAL FEATURES (if neighbor data provided) ===
        if neighbor_cases is not None:
            df['neighbor_avg_cases'] = neighbor_cases
            df['spatial_lag'] = df['neighbor_avg_cases'] - df['cases_ma_7']
        else:
            df['neighbor_avg_cases'] = df['cases_ma_7']  # Fallback: use own average
            df['spatial_lag'] = 0
        
        # === INTERACTION FEATURES ===
        df['temp_x_cases_lag7'] = df['temp'] * df['cases_lag_7']
        df['rainfall_x_temp'] = df['rainfall'] * df['temp']
        
        # Target variables
        # Predict cases 7 days ahead
        df['target_cases'] = df['cases'].shift(-7)
        
        # Select feature columns
        feature_cols = [
            'cases_lag_1', 'cases_lag_3', 'cases_lag_7', 'cases_lag_14',
            'cases_ma_7', 'cases_ma_14', 'cases_std_7', 'growth_rate_7d',
            'dayofyear', 'month_sin', 'month_cos', 'is_weekend',
            'temp', 'temp_anomaly', 'humidity', 'rainfall',
            'humidity_x_temp', 'vector_score',
            'neighbor_avg_cases', 'spatial_lag',
            'temp_x_cases_lag7', 'rainfall_x_temp'
        ]
        
        self.feature_names = feature_cols
        
        # Drop rows with NaN (due to lag features)
        df_clean = df.dropna()
        
        X = df_clean[feature_cols]
        y_cases = df_clean['target_cases']
        y_disease = df_clean['disease_type'] if 'disease_type' in df_clean.columns else None
        
        return X, y_cases, y_disease, df_clean
    
    def fit(self, historical_data, neighbor_data=None):
        """
        Train the model on historical data.
        
        Parameters:
        -----------
        historical_data : pd.DataFrame
            Must contain: date, cases, temp, humidity, rainfall
            Optional: disease_type (for classification)
        neighbor_data : dict or None
            {region_id: case_series} for spatial features
        """
        print(f"Training model for Region {self.region_id}...")
        
        # Prepare neighbor cases if available
        neighbor_cases = None
        if neighbor_data:
            # Average of all neighbors
            neighbor_df = pd.DataFrame(neighbor_data)
            neighbor_cases = neighbor_df.mean(axis=1)
        
        # Engineer features
        X, y_cases, y_disease, df_clean = self.engineer_features(
            historical_data, neighbor_cases
        )
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train case prediction model
        print("Training case predictor...")
        self.case_predictor.fit(X_scaled, y_cases)
        
        # Train disease classifier if labels available
        if y_disease is not None:
            print("Training disease classifier...")
            self.disease_classifier.fit(X_scaled, y_disease)
        
        # Evaluate
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_cases, test_size=0.2, shuffle=False  # Time series split
        )
        y_pred = self.case_predictor.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100
        
        print(f"Training complete!")
        print(f"MAE: {mae:.1f} cases")
        print(f"MAPE: {mape:.1f}%")
        
        self.is_trained = True
        self.training_info = {
            'mae': mae,
            'mape': mape,
            'samples': len(X),
            'features': len(feature_cols)
        }
        
        return self
    
    def predict(self, current_data, neighbor_data=None, days_ahead=7):
        """
        Make predictions for next N days.
        
        Returns:
        --------
        dict with predictions, confidence intervals, and risk assessment
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")
        
        # Engineer features for current data
        neighbor_cases = None
        if neighbor_data:
            neighbor_cases = pd.Series(neighbor_data).mean()
        
        X, _, _, _ = self.engineer_features(current_data, neighbor_cases)
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from all trees (for uncertainty)
        predictions = []
        for tree in self.case_predictor.estimators_:
            pred = tree.predict(X_scaled[-1:])  # Predict for last row
            predictions.append(pred[0])
        
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)
        
        # Confidence intervals (95%)
        ci_lower = max(0, mean_pred - 1.96 * std_pred)
        ci_upper = mean_pred + 1.96 * std_pred
        
        # Disease classification
        disease_probs = {}
        if hasattr(self, 'disease_classifier'):
            probs = self.disease_classifier.predict_proba(X_scaled[-1:])[0]
            classes = self.disease_classifier.classes_
            disease_probs = dict(zip(classes, probs))
        
        # Risk assessment
        current_cases = current_data['cases'].iloc[-1]
        trend = (mean_pred - current_cases) / (current_cases + 1)
        
        if mean_pred > 100 and trend > 0.3:
            risk_level = 'HIGH'
            risk_color = 'red'
        elif mean_pred > 50 or trend > 0.2:
            risk_level = 'MEDIUM'
            risk_color = 'amber'
        else:
            risk_level = 'LOW'
            risk_color = 'green'
        
        # Calculate R0 proxy (simplified)
        r0_proxy = 1 + (trend * 2) if trend > 0 else max(0.5, 1 + trend)
        
        return {
            'region_id': self.region_id,
            'prediction_date': (pd.to_datetime(current_data['date'].iloc[-1]) + 
                              timedelta(days=7)).strftime('%Y-%m-%d'),
            'predicted_cases_7d': round(mean_pred, 1),
            'confidence_interval': [round(ci_lower, 1), round(ci_upper, 1)],
            'uncertainty': round(std_pred, 2),
            'current_cases': current_cases,
            'trend_7d': round(trend * 100, 1),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'r0_proxy': round(r0_proxy, 2),
            'disease_probabilities': disease_probs,
            'alert': risk_level == 'HIGH',
            'feature_importance': self.get_feature_importance()
        }
    
    def get_feature_importance(self):
        """Return top features driving predictions"""
        if not self.is_trained:
            return {}
        
        importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.case_predictor.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance.head(10).to_dict('records')
    
    def save(self, filepath):
        """Save trained model to disk"""
        joblib.dump({
            'case_predictor': self.case_predictor,
            'disease_classifier': self.disease_classifier if hasattr(self, 'disease_classifier') else None,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'training_info': self.training_info
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load trained model from disk"""
        data = joblib.load(filepath)
        self.case_predictor = data['case_predictor']
        self.disease_classifier = data['disease_classifier']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.training_info = data['training_info']
        self.is_trained = True
        print(f"Model loaded from {filepath}")


# === DEMONSTRATION WITH SYNTHETIC DATA ===

def generate_synthetic_data(region_name, start_date='2020-01-01', days=1000, 
                           base_cases=20, disease_seasonality='dengue'):
    """
    Generate realistic synthetic disease data for testing.
    Dengue: peaks in warm, rainy months
    Influenza: peaks in cold, dry months
    """
    dates = pd.date_range(start=start_date, periods=days, freq='D')
    df = pd.DataFrame({'date': dates})
    
    # Seasonal patterns
    df['dayofyear'] = df['date'].dt.dayofyear
    
    if disease_seasonality == 'dengue':
        # Dengue: peaks in late summer/early fall (days 200-300)
        seasonal_factor = 1 + 2 * np.sin((df['dayofyear'] - 200) * 2 * np.pi / 365) ** 2
        seasonal_factor = seasonal_factor.clip(0.3, 3)
        
        # Weather: hot and wet during peak season
        df['temp'] = 25 + 8 * np.sin((df['dayofyear'] - 15) * 2 * np.pi / 365) + np.random.normal(0, 2, days)
        df['rainfall'] = 50 + 100 * seasonal_factor + np.random.exponential(20, days)
        df['humidity'] = 60 + 20 * seasonal_factor + np.random.normal(0, 5, days)
        
    else:  # influenza
        # Flu: peaks in winter (days 0-60 and 300-365)
        winter_mask = (df['dayofyear'] < 60) | (df['dayofyear'] > 300)
        seasonal_factor = np.where(winter_mask, 3, 0.5)
        
        # Weather: cold and dry
        df['temp'] = 15 - 10 * np.sin((df['dayofyear'] - 15) * 2 * np.pi / 365) + np.random.normal(0, 3, days)
        df['rainfall'] = 30 + np.random.exponential(15, days)
        df['humidity'] = 40 + np.random.normal(0, 10, days)
    
    # Generate cases with autocorrelation (today depends on yesterday)
    cases = []
    prev_cases = base_cases
    
    for i in range(days):
        # Base + seasonal + weather effect + noise + autocorrelation
        weather_effect = (df['temp'].iloc[i] * df['rainfall'].iloc[i] / 1000) if disease_seasonality == 'dengue' else 0
        
        case_count = max(0, int(
            base_cases * seasonal_factor.iloc[i] + 
            weather_effect * 10 +
            0.7 * prev_cases +  # Autocorrelation
            np.random.poisson(5)  # Random noise
        ))
        
        cases.append(case_count)
        prev_cases = case_count * 0.3  # Decay factor
    
    df['cases'] = cases
    df['disease_type'] = disease_seasonality
    
    return df


def run_demo():
    """Complete working demonstration"""
    print("=" * 60)
    print("REGIONAL DISEASE SURVEILLANCE MODEL - DEMO")
    print("=" * 60)
    
    # Generate data for 3 connected regions
    print("\n1. Generating synthetic training data...")
    
    region_a = generate_synthetic_data('North_District', days=800, disease_seasonality='dengue')
    region_b = generate_synthetic_data('Central_District', days=800, base_cases=30, disease_seasonality='dengue')
    region_c = generate_synthetic_data('South_District', days=800, base_cases=15, disease_seasonality='dengue')
    
    # Add some cross-region correlation (spatial effect)
    region_b['cases'] = (region_b['cases'] * 0.8 + region_a['cases'].shift(3) * 0.2).fillna(region_b['cases'])
    region_c['cases'] = (region_c['cases'] * 0.9 + region_b['cases'].shift(2) * 0.1).fillna(region_c['cases'])
    
    print(f"   Region A (North): {len(region_a)} days")
    print(f"   Region B (Central): {len(region_b)} days")
    print(f"   Region C (South): {len(region_c)} days")
    
    # Train model for Region B (central, connected to both)
    print("\n2. Training model for Central District...")
    model = RegionalDiseaseModel(region_id='Central_District')
    
    # Use neighbors A and C as spatial features
    neighbor_data = {
        'North_District': region_a['cases'],
        'South_District': region_c['cases']
    }
    
    model.fit(region_b, neighbor_data)
    
    # Generate test data (last 30 days)
    print("\n3. Making predictions...")
    test_data = generate_synthetic_data('Central_District', start_date='2022-06-01', days=30)
    
    prediction = model.predict(test_data, neighbor_data={
        'North_District': region_a['cases'].iloc[-30:].values,
        'South_District': region_c['cases'].iloc[-30:].values
    })
    
    # Display results
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print(f"Region: {prediction['region_id']}")
    print(f"Prediction Date: {prediction['prediction_date']}")
    print(f"Current Cases: {prediction['current_cases']}")
    print(f"Predicted Cases (7d): {prediction['predicted_cases_7d']}")
    print(f"Confidence Interval: [{prediction['confidence_interval'][0]}, {prediction['confidence_interval'][1]}]")
    print(f"Trend: {prediction['trend_7d']}%")
    print(f"R₀ Proxy: {prediction['r0_proxy']}")
    print(f"Risk Level: {prediction['risk_level']} ({prediction['risk_color']})")
    print(f"ALERT TRIGGERED: {'YES' if prediction['alert'] else 'NO'}")
    
    print("\nTop 5 Important Features:")
    for i, feat in enumerate(prediction['feature_importance'][:5], 1):
        print(f"  {i}. {feat['feature']}: {feat['importance']:.3f}")
    
    # Save model
    print("\n4. Saving model...")
    model.save('disease_model_central.pkl')
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print("\nTo use in production:")
    print("  1. Replace synthetic data with real health department feeds")
    print("  2. Set up daily cron job to retrain model")
    print("  3. Deploy API endpoint for real-time predictions")
    
    return model, prediction


if __name__ == "__main__":
    model, prediction = run_demo()