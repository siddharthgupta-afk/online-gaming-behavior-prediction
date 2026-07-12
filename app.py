import pandas as pd
import joblib
import gradio as gr

# ==========================================================
# Load Saved Model & Label Encoders
# ==========================================================
model = joblib.load("gaming_model.pkl")
encoders = joblib.load("gaming_label_encoders.pkl")


# ==========================================================
# Prediction Function
# ==========================================================
def predict_engagement(
    PlayerID,
    Age,
    Gender,
    Location,
    GameGenre,
    PlayTimeHours,
    InGamePurchases,
    GameDifficulty,
    SessionsPerWeek,
    AvgSessionDurationMinutes,
    PlayerLevel,
    AchievementsUnlocked
):

    try:

        df = pd.DataFrame({
            "PlayerID":[PlayerID],
            "Age":[Age],
            "Gender":[Gender],
            "Location":[Location],
            "GameGenre":[GameGenre],
            "PlayTimeHours":[PlayTimeHours],
            "InGamePurchases":[InGamePurchases],
            "GameDifficulty":[GameDifficulty],
            "SessionsPerWeek":[SessionsPerWeek],
            "AvgSessionDurationMinutes":[AvgSessionDurationMinutes],
            "PlayerLevel":[PlayerLevel],
            "AchievementsUnlocked":[AchievementsUnlocked]
        })


        categorical_columns = [
            "Gender",
            "Location",
            "GameGenre",
            "GameDifficulty"
        ]


        for col in categorical_columns:
            df[col] = encoders[col].transform(df[col])


        prediction = model.predict(df)[0]

        # Decode prediction if EngagementLevel encoder exists
        if "EngagementLevel" in encoders:
            prediction = encoders["EngagementLevel"].inverse_transform([prediction])[0]

        return f"🎮 Predicted Engagement Level: {prediction}"


    except Exception as e:
        return f"❌ Error: {str(e)}"



# ==========================================================
# Gradio Interface
# ==========================================================

demo = gr.Interface(
    fn=predict_engagement,

    inputs=[

        gr.Number(label="Player ID", value=50000),

        gr.Number(label="Age", value=25),

        gr.Dropdown(
            choices=["Male","Female"],
            label="Gender"
        ),

        gr.Dropdown(
            choices=["USA","Europe","Asia","Other"],
            label="Location"
        ),

        gr.Dropdown(
            choices=["Action","Adventure","RPG","Simulation","Sports","Strategy"],
            label="Game Genre"
        ),

        gr.Number(label="Play Time Hours", value=15),

        gr.Dropdown(
            choices=[0,1],
            label="In Game Purchases (0 = No, 1 = Yes)"
        ),

        gr.Dropdown(
            choices=["Easy","Medium","Hard"],
            label="Game Difficulty"
        ),

        gr.Number(label="Sessions Per Week", value=8),

        gr.Number(label="Average Session Duration (Minutes)", value=120),

        gr.Number(label="Player Level", value=50),

        gr.Number(label="Achievements Unlocked", value=100)

    ],

    outputs=gr.Textbox(label="Prediction"),

    title="🎮 Online Gaming Behavior Prediction",

    description="""
Predict the engagement level of an online gamer using a Decision Tree Machine Learning model.
""",

    theme=gr.themes.Soft()

)


demo.launch()