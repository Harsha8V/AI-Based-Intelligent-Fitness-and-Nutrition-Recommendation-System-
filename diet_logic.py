import pandas as pd


def calculate_bmr(weight, height, age, gender):

    if gender == "male":
        bmr = (10 * weight) + (6.25 * height) - (5 * age) + 5
    else:
        bmr = (10 * weight) + (6.25 * height) - (5 * age) - 161

    return bmr


def generate_diet_plan(weight, height, age, gender, activity_level, goal, ingredients):

    # -------------------------
    # BMR & TDEE Calculation
    # -------------------------

    bmr = calculate_bmr(weight, height, age, gender)
    tdee = bmr * activity_level

    if goal == "fat_loss":
        target_calories = tdee - 500
    elif goal == "muscle_gain":
        target_calories = tdee + 300
    else:
        target_calories = tdee

    ingredients = [i.strip().lower() for i in ingredients]

    # -------------------------
    # Ingredient Nutrition Summary
    # -------------------------

    nutrition_df = pd.read_csv("data/nutrition_data.csv")

    selected_foods = nutrition_df[
        nutrition_df["Food"].str.lower().isin(ingredients)
    ]

    total_calories = selected_foods["Calories"].sum()
    total_protein = selected_foods["Protein"].sum()

    diet_summary = f"BMR: {int(bmr)} kcal\n"
    diet_summary += f"TDEE: {int(tdee)} kcal\n"
    diet_summary += f"Target Calories: {int(target_calories)} kcal\n"
    diet_summary += f"Selected Ingredients Calories: {int(total_calories)} kcal\n"
    diet_summary += f"Total Protein: {int(total_protein)} g\n"

    # -------------------------
    # Intelligent Recipe Selection
    # -------------------------

    recipes_df = pd.read_csv("data/recipes.csv")

    best_recipe = None
    best_score = 0

    for _, row in recipes_df.iterrows():

        recipe_ingredients = [
            i.strip().lower()
            for i in row["Ingredients"].split(",")
        ]

        # Count matching ingredients
        match_count = sum(
            1 for item in recipe_ingredients if item in ingredients
        )

        match_percentage = match_count / len(recipe_ingredients)

        # Accept if at least 50% ingredients match
        if match_percentage >= 0.5 and row["Calories"] <= target_calories:

            if goal == "muscle_gain":
                # prioritize high protein
                score = match_percentage * row["Protein"]
            else:
                # prioritize lower calorie
                score = match_percentage / row["Calories"]

            if score > best_score:
                best_score = score
                best_recipe = row

    # Fallback logic (never returns empty)
    if best_recipe is not None:
        recommended_recipe = (
            f"{best_recipe['Recipe']} "
            f"({best_recipe['Calories']} kcal, "
            f"{best_recipe['Protein']}g protein)"
        )
    else:
        fallback = recipes_df.sort_values("Calories").iloc[0]
        recommended_recipe = (
            f"{fallback['Recipe']} "
            f"(Fallback Option - {fallback['Calories']} kcal)"
        )

    return diet_summary, recommended_recipe