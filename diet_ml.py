import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings

warnings.filterwarnings("ignore")

def calculate_bmr(weight, height, age, gender):
    if gender == "male":
        return (10 * weight) + (6.25 * height) - (5 * age) + 5
    return (10 * weight) + (6.25 * height) - (5 * age) - 161

def calculate_macros(target_calories, goal):
    if goal == "fat_loss":
        p_pct, c_pct, f_pct = 0.40, 0.30, 0.30
    elif goal == "muscle_gain":
        p_pct, c_pct, f_pct = 0.30, 0.45, 0.25
    else: 
        p_pct, c_pct, f_pct = 0.30, 0.40, 0.30

    protein_g = (target_calories * p_pct) / 4
    carbs_g = (target_calories * c_pct) / 4
    fats_g = (target_calories * f_pct) / 9

    return int(protein_g), int(carbs_g), int(fats_g)

def generate_diet_plan_ml(weight, height, age, gender, activity_level, goal, ingredients):
    bmr = calculate_bmr(weight, height, age, gender)
    tdee = bmr * activity_level

    if goal == "fat_loss":
        target_calories = tdee - 500
    elif goal == "muscle_gain":
        target_calories = tdee + 300
    else:
        target_calories = tdee

    protein_g, carbs_g, fats_g = calculate_macros(target_calories, goal)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "data", "recipes.csv")
    df = pd.read_csv(csv_path)
    
    meal_calorie_limit = target_calories * 0.40 
    df_filtered = df[df["Calories"] <= meal_calorie_limit].reset_index(drop=True)
    
    if df_filtered.empty:
        df_filtered = df.copy()
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df_filtered['Ingredients'])
    
    user_query = " ".join(ingredients)
    user_vec = vectorizer.transform([user_query])
    
    similarity_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    df_filtered['similarity'] = similarity_scores
    
    if goal == "muscle_gain":
        df_filtered['final_score'] = (df_filtered['similarity'] * 0.5) + ((df_filtered['Protein'] / df_filtered['Calories']) * 100 * 0.5)
    elif goal == "fat_loss":
        df_filtered['final_score'] = (df_filtered['similarity'] * 0.6) + ((1 / df_filtered['Calories']) * 100 * 0.4)
    else:
        df_filtered['final_score'] = df_filtered['similarity']
        
    top_matches = df_filtered.sort_values(by='final_score', ascending=False).head(2)
    
    if not top_matches.empty and top_matches.iloc[0]['similarity'] > 0.05:
        best = top_matches.iloc[0]
        match_pct = round(best['similarity'] * 100)
        
        recommended_recipe = (
            f"⭐ Primary Match: {best['Recipe']} (ML Confidence: {match_pct}%)\n"
            f"   • Calories: {best['Calories']} kcal\n"
            f"   • Protein: {best['Protein']}g\n"
            f"   • Uses: {best['Ingredients']}\n"
        )
        
        if len(top_matches) > 1:
            alt = top_matches.iloc[1]
            alt_pct = round(alt['similarity'] * 100)
            recommended_recipe += (
                f"\n💡 Alternative Option: {alt['Recipe']}\n"
                f"   • {alt['Calories']} kcal, {alt['Protein']}g protein ({alt_pct}% match)"
            )
    else:
        recommended_recipe = "No high-confidence recipes found for your exact ingredients. Try adding staples like 'chicken, rice, spinach' to your list."

    diet_summary = (
        f"📊 DAILY METABOLIC TARGETS\n"
        f"--------------------------\n"
        f"BMR (Resting Energy): {int(bmr)} kcal\n"
        f"TDEE (Total Burn):    {int(tdee)} kcal\n"
        f"Target Intake:        {int(target_calories)} kcal\n\n"
        f"🥩 RECOMMENDED MACROS\n"
        f"--------------------------\n"
        f"Protein: {protein_g}g\n"
        f"Carbs:   {carbs_g}g\n"
        f"Fats:    {fats_g}g"
    )

    return diet_summary, recommended_recipe