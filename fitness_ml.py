import pandas as pd
import joblib
import os
import warnings

warnings.filterwarnings("ignore")

def analyze_fitness_ml(body_fat, muscle, goal, fat_area):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    
    rf_model = joblib.load(os.path.join(model_dir, 'fitness_rf_model.pkl'))
    le_goal = joblib.load(os.path.join(model_dir, 'le_goal.pkl'))
    le_area = joblib.load(os.path.join(model_dir, 'le_area.pkl'))
    
    goal_encoded = le_goal.transform([goal])[0]
    area_encoded = le_area.transform([fat_area])[0]
    
    prediction = rf_model.predict([[body_fat, muscle, goal_encoded, area_encoded]])[0]
    
    csv_path = os.path.join(base_dir, "data", "exercise_data.csv")
    df = pd.read_csv(csv_path)
    
    if goal == "fat_loss":
        focus_df = df[df["primaryGroup"] == prediction].sort_values(by="MET", ascending=False)
    elif goal == "muscle_gain":
        focus_df = df[(df["primaryGroup"] == prediction) & (df["difficulty"].isin(["Moderate", "Hard"]))]
    else:
        focus_df = df[df["primaryGroup"] == prediction]
        
    if focus_df.empty:
        focus_df = df[df["primaryGroup"] == prediction]
        
    primary_exercises = focus_df["name"].head(4).tolist()
    
    # Append Finishers based on body fat
    if body_fat > 25 or goal == "fat_loss":
        finisher_df = df[df["primaryGroup"].isin(["Core", "Abs", "Cardio"])].sort_values(by="MET", ascending=False)
        finishers = finisher_df["name"].head(2).tolist()
    else:
        finisher_df = df[df["primaryGroup"].isin(["Core", "Abs"])]
        finishers = finisher_df["name"].head(1).tolist()
        
    all_exercises = primary_exercises + finishers
    
    if not all_exercises:
        all_exercises = ["No specific exercises found. Try general cardio."]
        
    routine_str = " | ".join(all_exercises)
    explanation = f"ML Target: {prediction}. Optimized for {goal} with appended core/cardio finishers."
    
    return routine_str, explanation