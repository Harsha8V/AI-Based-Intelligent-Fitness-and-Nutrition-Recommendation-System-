import pandas as pd

def analyze_fitness(body_fat, muscle, goal, fat_area):

    df = pd.read_csv("data/exercise_data.csv")

    # Determine fat level
    if body_fat > 25:
        fat_level = "High"
    elif body_fat >= 18:
        fat_level = "Normal"
    else:
        fat_level = "Low"

    # Map fat area to muscle groups
    if fat_area == "upper":
        target_groups = ["Chest", "Back", "Shoulders", "Arms"]
    elif fat_area == "mid":
        target_groups = ["Core", "Abs", "Full Body"]
    elif fat_area == "lower":
        target_groups = ["Legs", "Glutes"]
    else:
        target_groups = ["Full Body"]

    # Filter exercises
    filtered = df[df["primaryGroup"].isin(target_groups)]

    # Additional rule: If fat loss → prefer high MET
    if goal == "fat_loss":
        filtered = filtered[filtered["MET"] >= 5]

    # If muscle gain → moderate difficulty strength exercises
    elif goal == "muscle_gain":
        filtered = filtered[filtered["difficulty"].isin(["Moderate", "Hard"])]

    # Select top 5 exercises
    exercises = filtered["name"].head(5).tolist()

    if not exercises:
        exercises = ["No suitable exercises found."]

    explanation = f"Fat level: {fat_level}. Exercises selected targeting {fat_area} region."

    return ", ".join(exercises), explanation