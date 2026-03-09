from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

app = Flask(__name__)

# Load model and preprocessing objects
model = joblib.load("bigmart_xgb_model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")

feature_columns = [
    'Item_Weight',
    'Item_Fat_Content',
    'Item_Visibility',
    'Item_Type',
    'Item_MRP',
    'Outlet_Establishment_Year',
    'Outlet_Size',
    'Outlet_Location_Type',
    'Outlet_Type',
    'Outlet_Age'
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        form_data = request.form.to_dict()

        Item_Weight = float(form_data["Item_Weight"])
        Item_Fat_Content = form_data["Item_Fat_Content"]
        Item_Visibility = float(form_data["Item_Visibility"])
        Item_Type = form_data["Item_Type"]
        Item_MRP = float(form_data["Item_MRP"])
        Outlet_Establishment_Year = int(form_data["Outlet_Establishment_Year"])
        Outlet_Size = form_data["Outlet_Size"]
        Outlet_Location_Type = form_data["Outlet_Location_Type"]
        Outlet_Type = form_data["Outlet_Type"]

        current_year = datetime.now().year
        Outlet_Age = current_year - Outlet_Establishment_Year

        input_data = {
            "Item_Weight": Item_Weight,
            "Item_Fat_Content": Item_Fat_Content,
            "Item_Visibility": Item_Visibility,
            "Item_Type": Item_Type,
            "Item_MRP": Item_MRP,
            "Outlet_Establishment_Year": Outlet_Establishment_Year,
            "Outlet_Size": Outlet_Size,
            "Outlet_Location_Type": Outlet_Location_Type,
            "Outlet_Type": Outlet_Type,
            "Outlet_Age": Outlet_Age
        }

        df = pd.DataFrame([input_data])

        for col, encoder in encoders.items():
            if col in df.columns:
                df[col] = encoder.transform(df[col])

        df = df[feature_columns]

        df_scaled = scaler.transform(df)

        pred_log = model.predict(df_scaled)

        prediction = int(round(np.expm1(pred_log)[0]))

        return render_template(
            "index.html",
            prediction_text=f"Estimated Item Sales: {prediction}",
            form_data=form_data
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)