import dash
from dash import dcc, html
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# --- 1. Load Data ---
# Load the pre-cleaned data and feature importances
try:
    df = pd.read_csv('data/cleaned_data_for_dashboard.csv')
    df_importance = pd.read_csv('data/feature_importance.csv')
except FileNotFoundError:
    print("Error: Could not find 'cleaned_data_for_dashboard.csv' or 'feature_importance.csv'")
    print("Please run the 'Save Your Cleaned Data' step in your notebook first.")
    exit()

# --- 2. Create Figures ---
# We are re-creating our plots using Plotly Express, which is interactive

# Figure 1: Distribution of Accident Severity (Bar Chart)
severity_counts = df['Accident_severity'].value_counts()
fig_severity = px.bar(
    severity_counts, 
    x=severity_counts.index, 
    y=severity_counts.values,
    title='Distribution of Accident Severity (Class Imbalance)',
    labels={'x': 'Accident Severity', 'y': 'Number of Accidents'}
)
fig_severity.update_layout(template='plotly_white')

# Figure 2: Proportions of Severity by Light Condition (Stacked Bar)
light_props = df.groupby('Light_conditions')['Accident_severity'].value_counts(normalize=True).unstack().fillna(0)
light_props = light_props.sort_values(by='Fatal injury', ascending=False)
fig_light = px.bar(
    light_props,
    x=light_props.index,
    y=['Slight Injury', 'Serious Injury', 'Fatal injury'],
    title='Proportion of Accident Severity by Light Condition',
    labels={'x': 'Light Condition', 'value': 'Proportion'},
    color_discrete_map={
        'Slight Injury': '#ADD8E6',
        'Serious Injury': '#FFA500',
        'Fatal injury': '#DC143C'
    },
    template='plotly_white'
)

# Figure 3: Feature Importance (Horizontal Bar)
fig_importance = px.bar(
    df_importance.head(20),
    x='importance',
    y='feature',
    orientation='h',
    title='Top 20 Most Important Features (Random Forest)',
    labels={'feature': 'Feature', 'importance': 'Importance'},
    template='plotly_white'
)
fig_importance.update_layout(yaxis={'categoryorder':'total ascending'}) # Show most important at top


# --- 3. Initialize the Dash App ---
app = dash.Dash(__name__)

# --- 4. Define the Dashboard Layout ---
app.layout = html.Div(style={'fontFamily': 'Arial, sans-serif', 'backgroundColor': '#f4f4f4', 'padding': '20px'}, children=[
    
    # Title
    html.H1(
        children='Road Accident Severity Prediction Dashboard',
        style={'textAlign': 'center', 'color': '#333'}
    ),

    html.Hr(),

    # Row 1: Key Model Findings
    html.H2('Model Findings & Feature Importance', style={'color': '#555'}),
    html.P(
        "We trained three models (Random Forest, XGBoost, Neural Network) to predict accident severity. "
        "Due to the severe class imbalance (very few 'Fatal' accidents), all models struggled to predict "
        "the rarest class. The XGBoost model performed best, but the Random Forest model provided the "
        "clearest feature importances.",
        style={'fontSize': '16px'}
    ),
    
    dcc.Graph(
        id='feature-importance-chart',
        figure=fig_importance,
        style={'height': '600px'}
    ),

    html.Hr(),

    # Row 2: Exploratory Data Analysis
    html.H2('Exploratory Data Analysis', style={'color': '#555'}),
    
    html.Div(className='row', style={'display': 'flex'}, children=[
        # Left Chart (Imbalance)
        dcc.Graph(
            id='severity-chart',
            figure=fig_severity,
            style={'width': '50%', 'display': 'inline-block'}
        ),
        
        # Right Chart (Light Conditions)
        dcc.Graph(
            id='light-chart',
            figure=fig_light,
            style={'width': '50%', 'display': 'inline-block'}
        )
    ])
])

# --- 5. Run the App ---
if __name__ == '__main__':
    app.run(debug=False) # <-- This hides the Dev Tools

    #..\venv\Scripts\activate
    #python app.py