from flask import Flask, render_template, request
from fitness_ml import analyze_fitness_ml
from diet_ml import generate_diet_plan_ml

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/result", methods=["POST"])
def result():
    weight = float(request.form.get("weight"))
    height = float(request.form.get("height"))
    age = int(request.form.get("age"))
    gender = request.form.get("gender")
    activity_level = float(request.form.get("activity_level"))
    body_fat = float(request.form.get("body_fat"))
    muscle = float(request.form.get("muscle"))
    goal = request.form.get("goal")
    fat_area = request.form.get("fat_area", "balanced")
    ingredients = request.form.get("ingredients").split(",")

    # Clean ingredient input (remove extra spaces)
    ingredients = [i.strip().lower() for i in ingredients if i.strip()]

    workout, explanation = analyze_fitness_ml(
        body_fat,
        muscle,
        goal,
        fat_area
    )

    diet_summary, recipe = generate_diet_plan_ml(
        weight,
        height,
        age,
        gender,
        activity_level,
        goal,
        ingredients
    )

    return render_template(
        "result.html",
        workout=workout,
        explanation=explanation,
        diet=diet_summary,
        recipe=recipe
    )

if __name__ == "__main__":
    app.run(debug=True)