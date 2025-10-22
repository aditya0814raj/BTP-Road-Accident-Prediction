import dash
from dash import dcc, html, Input, Output, State
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import joblib
import numpy as np

# --- 1. Load Data, Models, and Column Lists ---
try:
    # Load dashboard charts
    df = pd.read_csv('data/cleaned_data_for_dashboard.csv')
    df_importance = pd.read_csv('data/feature_importance.csv')
    
    # Load model files
    model = joblib.load('model.joblib')
    scaler = joblib.load('scaler.joblib')
    model_columns = joblib.load('model_columns.joblib')
    
except Exception as e:
    print(f"Error loading files: {e}")
    print("Please run the 'Save' steps in your notebook first.")
    exit()

# --- 2. Create Figures (Same as before) ---
# Figure 1: Distribution of Accident Severity
severity_counts = df['Accident_severity'].value_counts()
fig_severity = px.bar(
    severity_counts, x=severity_counts.index, y=severity_counts.values,
    title='Distribution of Accident Severity (Class Imbalance)',
    labels={'x': 'Accident Severity', 'y': 'Number of Accidents'}
)
fig_severity.update_layout(template='plotly_white')

# Figure 2: Proportions by Light Condition
light_props = df.groupby('Light_conditions')['Accident_severity'].value_counts(normalize=True).unstack().fillna(0)
light_props = light_props.sort_values(by='Fatal injury', ascending=False)
fig_light = px.bar(
    light_props, x=light_props.index, y=['Slight Injury', 'Serious Injury', 'Fatal injury'],
    title='Proportion of Accident Severity by Light Condition',
    labels={'x': 'Light Condition', 'value': 'Proportion'},
    color_discrete_map={'Slight Injury': '#ADD8E6', 'Serious Injury': '#FFA500', 'Fatal injury': '#DC143C'},
    template='plotly_white'
)

# Figure 3: Feature Importance
fig_importance = px.bar(
    df_importance.head(20), x='importance', y='feature', orientation='h',
    title='Top 20 Most Important Features (Random Forest)',
    labels={'feature': 'Feature', 'importance': 'Importance'},
    template='plotly_white'
)
fig_importance.update_layout(yaxis={'categoryorder':'total ascending'})

# --- 3. Helper Dictionaries for Dropdowns ---
# We get these from our notebook's EDA
light_options = df['Light_conditions'].unique()
day_options = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
weather_options = df['Weather_conditions'].unique()

# --- 4. Initialize the Dash App ---
app = dash.Dash(__name__)
server = app.server

# --- 5. Define the Dashboard Layout ---

app.layout = html.Div(style={'fontFamily': 'Arial, sans-serif', 'backgroundColor': '#f4f4f4', 'padding': '20px'}, children=[
     
     html.H1("🚗 Road Accident Severity Dashboard",
            style={'textAlign': 'center', 'color': '#DC143C'}),
    
    
    # --- NEW: Prediction Section ---
    html.Div(style={'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 4px 8px 0 rgba(0,0,0,0.2)'}, children=[

    
        html.H2("🔍 Live Accident Severity Prediction", style={'textAlign': 'center','color': '#003366'}),
        html.P('Select the accident conditions to predict the severity.', style={'textAlign': 'center'}),
        
        html.Div(style={'display': 'flex', 'justifyContent': 'space-around', 'flexWrap': 'wrap'}, children=[
            # Input Column 1
            html.Div(style={'width': '30%', 'padding': '10px'}, children=[
                html.Label('Hour of Day (0-23):'),
                dcc.Slider(id='hour-slider', min=0, max=23, step=1, value=17, marks={i: str(i) for i in range(0, 24, 2)}),
                html.Br(),
                html.Label('Light Conditions:'),
                dcc.Dropdown(id='light-dropdown', options=light_options, value=light_options[0]),
            ]),
            # Input Column 2
            html.Div(style={'width': '30%', 'padding': '10px'}, children=[
                html.Label('Day of Week:'),
                dcc.Dropdown(id='day-dropdown', options=day_options, value='Monday'),
                html.Br(),
                html.Label('Weather Conditions:'),
                dcc.Dropdown(id='weather-dropdown', options=weather_options, value=weather_options[0]),
            ]),
            # Input Column 3
            html.Div(style={'width': '30%', 'padding': '10px'}, children=[
                html.Label('Number of Vehicles:'),
                dcc.Input(id='vehicles-input', type='number', value=2, min=1, step=1),
                html.Br(),
                html.Br(),
                html.Label('Number of Casualties:'),
                dcc.Input(id='casualties-input', type='number', value=1, min=1, step=1),
            ]),
        ]),
        
        # Predict Button
        html.Div(style={'textAlign': 'center', 'marginTop': '20px'}, children=[
            html.Button('Predict Severity', id='predict-button', n_clicks=0, 
                        style={'fontSize': '18px', 'padding': '10px 20px', 'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none', 'borderRadius': '5px'})
        ]),
        
        # Prediction Output
        html.H2(id='prediction-output', style={'textAlign': 'center', 'color': '#DC143C', 'marginTop': '20px'})
    ]),
    # --- END: Prediction Section ---

    html.Hr(),
    html.H2('Model Findings & Feature Importance', style={'color': '#003366'}),
    html.P(
        "The model's predictions are based on features found to be important. The chart below (from a Random Forest model) "
        "shows that 'Hour', 'Number_of_casualties', and 'Light_conditions' are top predictors.",
        style={'fontSize': '16px'}
    ),
    dcc.Graph(id='feature-importance-chart', figure=fig_importance, style={'height': '600px'}),

    html.Hr(),
    html.H2('Exploratory Data Analysis', style={'color': '#003366'}),
    html.Div(className='row', style={'display': 'flex'}, children=[
        dcc.Graph(id='severity-chart', figure=fig_severity, style={'width': '50%', 'display': 'inline-block'}),
        dcc.Graph(id='light-chart', figure=fig_light, style={'width': '50%', 'display': 'inline-block'})
    ])
])



# --- 6. Define the Callback Function ---
# This is the "brain" that connects the inputs to the output
@app.callback(
    Output('prediction-output', 'children'),
    Input('predict-button', 'n_clicks'),
    [State('hour-slider', 'value'),
     State('light-dropdown', 'value'),
     State('day-dropdown', 'value'),
     State('weather-dropdown', 'value'),
     State('vehicles-input', 'value'),
     State('casualties-input', 'value')]
)
def update_prediction(n_clicks, hour, light, day, weather, vehicles, casualties):
    if n_clicks == 0:
        return "" # Don't show anything until the button is clicked

    # 1. Create a zero-filled DataFrame with the model's columns
    input_data = pd.DataFrame(columns=model_columns, data=np.zeros((1, len(model_columns))))

    # 2. Update the DataFrame with the user's input
    try:
        # Simple features
        input_data['Hour'] = int(hour)
        input_data['Number_of_vehicles_involved'] = int(vehicles)
        input_data['Number_of_casualties'] = int(casualties)
        
        # One-hot encoded features
        # We set the one corresponding column to 1
        day_col = f'Day_of_week_{day}'
        if day_col in input_data.columns:
            input_data[day_col] = 1
            
        light_col = f'Light_conditions_{light}'
        if light_col in input_data.columns:
            input_data[light_col] = 1
        
        weather_col = f'Weather_conditions_{weather}'
        if weather_col in input_data.columns:
            input_data[weather_col] = 1
            
    except Exception as e:
        return f"Error processing input: {e}"

    # 3. Scale the input data using the loaded scaler
    try:
        input_data_scaled = scaler.transform(input_data)
    except Exception as e:
        return f"Error scaling data: {e}. Did you re-run the scaler step?"

    # 4. Make the prediction
    prediction = model.predict(input_data_scaled)
    
    # 5. Map the prediction back to a readable string
    severity_map = {0: 'Slight Injury', 1: 'Serious Injury', 2: 'Fatal Injury'}
    result = severity_map.get(prediction[0], 'Unknown')

    # Return the final prediction
    return f"Predicted Severity: {result}"

# --- 7. Run the App ---
if __name__ == '__main__':
    app.run(debug=False)


    #..\venv\Scripts\activate
    #python app.py