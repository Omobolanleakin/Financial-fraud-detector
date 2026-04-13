# from flask import Flask, request, render_template
# import pickle
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio

# app = Flask(__name__)

# # Load the trained model and training columns
# with open('model/random_forest_model.pkl', 'rb') as model_file:
#     model = pickle.load(model_file)

# with open('model/columns.pkl', 'rb') as columns_file:
#     columns = pickle.load(columns_file)

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     user_input = request.form.to_dict()
#     input_df = pd.DataFrame([user_input])
#     input_df = pd.get_dummies(input_df).reindex(columns=columns, fill_value=0)
#     prediction = model.predict(input_df)
#     category = 'Good' if prediction[0] == 'Good' else 'Risky'
    
#     # Generate charts
#     df = pd.DataFrame({'Category': ['Good', 'Risky'], 'Count': [476, 124]})  # Sample data, replace with actual counts if available
#     bar_chart = px.bar(df, x='Category', y='Count', title='Category Distribution')
#     pie_chart = px.pie(df, names='Category', values='Count', title='Category Distribution')
    
#     bar_chart_html = pio.to_html(bar_chart, full_html=False)
#     pie_chart_html = pio.to_html(pie_chart, full_html=False)
    
#     return render_template('result.html', category=category, bar_chart=bar_chart_html, pie_chart=pie_chart_html)

# if __name__ == "__main__":
#     app.run(debug=True)




from flask import Flask, request, render_template
import pickle
import pandas as pd
import plotly.express as px
import plotly.io as pio
import os

app = Flask(__name__)

# Load the trained model from model2/
model_path = "model2/random_forest_model.pkl"
columns_path = "model2/columns.pkl"

if not os.path.exists(model_path) or not os.path.exists(columns_path):
    raise FileNotFoundError("Model or columns file missing! Train the model first by running train_model.py")

with open(model_path, "rb") as model_file:
    model = pickle.load(model_file)

with open(columns_path, "rb") as columns_file:
    columns = pickle.load(columns_file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    user_input = request.form.to_dict()

    # Convert necessary numeric fields
    for key in user_input:
        try:
            user_input[key] = float(user_input[key])
        except ValueError:
            pass  # Keep string for categorical fields

    # Convert input to DataFrame
    input_df = pd.DataFrame([user_input])
    input_df = pd.get_dummies(input_df).reindex(columns=columns, fill_value=0)

    # Make prediction
    prediction = model.predict(input_df)[0]
    category = "Good" if prediction == "Good" else "Risky"

    # Generate real-time charts
    df_counts = pd.DataFrame({"Category": ["Good", "Risky"], "Count": [sum(model.predict(input_df) == "Good"), sum(model.predict(input_df) == "Risky")]})
    bar_chart = px.bar(df_counts, x="Category", y="Count", title="Category Distribution")
    pie_chart = px.pie(df_counts, names="Category", values="Count", title="Category Distribution")

    bar_chart_html = pio.to_html(bar_chart, full_html=False)
    pie_chart_html = pio.to_html(pie_chart, full_html=False)

    return render_template("result.html", category=category, bar_chart=bar_chart_html, pie_chart=pie_chart_html)

if __name__ == "__main__":
    app.run(debug=True)
