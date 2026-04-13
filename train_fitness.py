import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def create_synthetic_data():
    np.random.seed(42)
    n_samples = 1000
    
    body_fat = np.random.uniform(10, 45, n_samples)
    muscle = np.random.uniform(20, 50, n_samples)
    goals = np.random.choice(["fat_loss", "muscle_gain", "maintenance"], n_samples)
    fat_areas = np.random.choice(["upper", "mid", "lower", "balanced"], n_samples)
    
    target_groups = []
    for i in range(n_samples):
        if fat_areas[i] == "upper":
            target_groups.append(np.random.choice(["Chest", "Back", "Shoulders", "Arms"]))
        elif fat_areas[i] == "mid":
            target_groups.append(np.random.choice(["Core", "Abs", "Full Body"]))
        elif fat_areas[i] == "lower":
            target_groups.append(np.random.choice(["Legs", "Glutes"]))
        else:
            target_groups.append("Full Body")
            
    return pd.DataFrame({
        "body_fat": body_fat,
        "muscle": muscle,
        "goal": goals,
        "fat_area": fat_areas,
        "target_group": target_groups
    })

def train_and_save_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    df = create_synthetic_data()

    le_goal = LabelEncoder()
    le_area = LabelEncoder()
    
    df['goal_encoded'] = le_goal.fit_transform(df['goal'])
    df['area_encoded'] = le_area.fit_transform(df['fat_area'])

    X = df[['body_fat', 'muscle', 'goal_encoded', 'area_encoded']]
    y = df['target_group']

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)

    joblib.dump(rf, os.path.join(model_dir, 'fitness_rf_model.pkl'))
    joblib.dump(le_goal, os.path.join(model_dir, 'le_goal.pkl'))
    joblib.dump(le_area, os.path.join(model_dir, 'le_area.pkl'))

    print(f"Training complete. Models saved to: {model_dir}")

if __name__ == "__main__":
    train_and_save_model()