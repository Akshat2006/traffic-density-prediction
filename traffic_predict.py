import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import math

def create_synthetic_data(num_rows=5000):
    print("1. Creating synthetic dataset...")
    
    timestamps = pd.to_datetime(pd.date_range(start='2023-01-01', periods=num_rows, freq='15T'))
    
    df = pd.DataFrame({'timestamp': timestamps})
    df['junction_id'] = 'JNC_01'
    
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    def get_travel_time(hour):
        if 7 <= hour <= 10 or 17 <= hour <= 20:
            return np.random.randint(1500, 2500)
        else:
            return np.random.randint(500, 1000)
            
    df['google_travel_time_sec'] = df['hour'].apply(get_travel_time) + np.random.randint(-100, 100, size=num_rows)
    df['google_distance_m'] = 5200
    
    df['weather_condition'] = np.random.choice(['Clear', 'Rain', 'Fog'], p=[0.7, 0.2, 0.1], size=num_rows)
    df['is_event_day'] = np.random.choice([0, 1], p=[0.95, 0.05], size=num_rows)
    
    base_count = 20
    hour_effect = df['hour'].apply(lambda h: 150 if 7 <= h <= 10 or 17 <= h <= 20 else 30)
    day_effect = df['day_of_week'].apply(lambda d: -20 if d >= 5 else 10)
    time_effect = (df['google_travel_time_sec'] / 10).astype(int)
    weather_effect = df['weather_condition'].apply(lambda w: 50 if w == 'Rain' else 0)
    event_effect = df['is_event_day'] * 100
    
    df['vehicle_count'] = base_count + hour_effect + day_effect + time_effect + weather_effect + event_effect + np.random.randint(1, 25, size=num_rows)
    
    print("Synthetic dataset created.")
    return df

def feature_engineer(df):
    print("2. Performing feature engineering...")
    
    df['hour_sin'] = np.sin(2 * math.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * math.pi * df['hour'] / 24.0)
    df['day_of_week_sin'] = np.sin(2 * math.pi * df['day_of_week'] / 7.0)
    df['day_of_week_cos'] = np.cos(2 * math.pi * df['day_of_week'] / 7.0)
    
    df['travel_time_per_meter'] = df['google_travel_time_sec'] / df['google_distance_m']
    
    df = pd.get_dummies(df, columns=['weather_condition'], prefix='weather')
    
    return df

def train_model(df):
    
    features = [
        'hour_sin', 'hour_cos', 'day_of_week_sin', 'day_of_week_cos', 'is_weekend',
        'google_travel_time_sec', 'google_distance_m', 'is_event_day',
        'travel_time_per_meter', 'weather_Clear', 'weather_Fog', 'weather_Rain'
    ]
    target = 'vehicle_count'
    
    for col in features:
        if col not in df.columns:
            df[col] = 0

    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
    
    print(f"3. Training model on {len(X_train)} samples...")
    
    lgbm = lgb.LGBMRegressor(
        objective='regression_l1',
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42
    )
    
    lgbm.fit(X_train, y_train,
             eval_set=[(X_test, y_test)],
             eval_metric='mae',
             callbacks=[lgb.early_stopping(100, verbose=True)])
    
    print("\n4. Evaluating model...")
    predictions = lgbm.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"  -> Mean Absolute Error (MAE) on Test Set: {mae:.2f} vehicles")
    print(f"  -> R-squared (R²) on Test Set: {r2:.2f}")
    
    return lgbm, features

def save_model(model, features, filename_prefix="traffic_model"):
    print(f"5. Saving model and feature list...")
    model_filename = f"{filename_prefix}.joblib"
    joblib.dump(model, model_filename)
    
    features_filename = f"{filename_prefix}_features.joblib"
    joblib.dump(features, features_filename)
    
    print(f"   Model saved to: {model_filename}")
    print(f"   Features saved to: {features_filename}")
    
def prediction_pipeline(input_data, model_prefix="traffic_model"):
    model = joblib.load(f"{model_prefix}.joblib")
    features = joblib.load(f"{model_prefix}_features.joblib")
    
    df = pd.DataFrame([input_data])
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    df = feature_engineer(df)
    
    for col in features:
        if col not in df.columns:
            df[col] = 0
    
    df_processed = df[features]
    
    prediction = model.predict(df_processed)[0]
    
    return round(prediction)

if __name__ == '__main__':
    raw_df = create_synthetic_data()
    
    processed_df = feature_engineer(raw_df.copy())
    
    model, feature_list = train_model(processed_df)
    
    save_model(model, feature_list)

    print("\n--- Simulating a real-time prediction request ---")
    
    new_request_data = {
        'timestamp': '2023-10-27 18:30:00',
        'junction_id': 'JNC_01',
        'google_travel_time_sec': 2200,
        'google_distance_m': 5200,
        'weather_condition': 'Clear',
        'is_event_day': 0
    }
    
    predicted_density = prediction_pipeline(new_request_data)
    
    print(f"\nInput Data: {new_request_data}")
    print(f"==> Predicted Vehicle Count: {predicted_density}")

    new_request_data_offpeak = {
        'timestamp': '2023-10-28 14:00:00',
        'junction_id': 'JNC_01',
        'google_travel_time_sec': 800,
        'google_distance_m': 5200,
        'weather_condition': 'Rain',
        'is_event_day': 0
    }

    predicted_density_offpeak = prediction_pipeline(new_request_data_offpeak)

    print(f"\nInput Data: {new_request_data_offpeak}")
    print(f"==> Predicted Vehicle Count: {predicted_density_offpeak}")