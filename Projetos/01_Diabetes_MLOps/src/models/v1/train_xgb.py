# Gradient xgboost
from xgboost import XGBClassifier
def train_xgb():
    model = XGBClassifier(random_state=42, eval_metric='logloss')
    
    return model

