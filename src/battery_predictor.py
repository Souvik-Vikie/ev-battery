import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

class BatteryLifePredictor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.rf_model = RandomForestRegressor(random_state=42)
        self.xgb_model = xgb.XGBRegressor(random_state=42)
        
    def prepare_data(self, X: pd.DataFrame, y: pd.Series):
        """
        Prepare data for model training.
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        return train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
    def train_models(self, X_train: np.ndarray, y_train: np.array):
        """
        Train both Random Forest and XGBoost models.
        """
        # Train Random Forest
        self.rf_model.fit(X_train, y_train)
        
        # Train XGBoost
        self.xgb_model.fit(X_train, y_train)
        
    def predict(self, X: pd.DataFrame):
        """
        Make predictions using both models and return their average.
        """
        X_scaled = self.scaler.transform(X)
        rf_pred = self.rf_model.predict(X_scaled)
        xgb_pred = self.xgb_model.predict(X_scaled)
        return (rf_pred + xgb_pred) / 2
    
    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """
        Get feature importance from both models.
        """
        rf_importance = pd.DataFrame({
            'feature': feature_names,
            'importance_rf': self.rf_model.feature_importances_
        })
        
        xgb_importance = pd.DataFrame({
            'feature': feature_names,
            'importance_xgb': self.xgb_model.feature_importances_
        })
        
        return pd.merge(rf_importance, xgb_importance, on='feature')
