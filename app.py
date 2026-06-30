import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sys
import os

# Add src to path so we can import our custom classes
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import our scratch classes (needed for pickle to work)
from linear_regression import LinearRegressionScratch
from decision_tree_regressor import DecisionTreeRegressorScratch, Node
from preprocessing import StandardScalerManual


# PAGE CONFIGURATION

st.set_page_config(
    page_title="🏏 IPL Score Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS STYLING

st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        background-color: #e74c3c;
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 10px 30px;
        border-radius: 10px;
        border: none;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #c0392b;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin-top: 20px;
    }
    .prediction-score {
        font-size: 60px;
        font-weight: bold;
        margin: 10px 0;
    }
    .stat-box {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# LOAD MODELS AND PREPROCESSORS

@st.cache_resource
def load_models():
    """Load all saved models and preprocessors."""
    with open('models/decision_tree_model.pkl', 'rb') as f:
        dt_model = pickle.load(f)
    with open('models/linear_regression_model.pkl', 'rb') as f:
        lr_model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    return dt_model, lr_model, scaler, feature_names

dt_model, lr_model, scaler, feature_names = load_models()

# CONSTANTS

TEAMS = [
    'Sunrisers Hyderabad',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Kings XI Punjab',
    'Chennai Super Kings',
    'Rajasthan Royals',
    'Delhi Capitals'
]

CITIES = [
    'Bangalore', 'Chandigarh', 'Delhi', 'Mumbai', 'Kolkata', 'Jaipur',
    'Hyderabad', 'Chennai', 'Cape Town', 'Port Elizabeth', 'Durban',
    'Centurion', 'East London', 'Johannesburg', 'Kimberley', 'Bloemfontein',
    'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala', 'Visakhapatnam',
    'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi', 'Bengaluru', 'Indore',
    'Dubai', 'Sharjah', 'Navi Mumbai'
]

# HEADER

st.markdown("<h1 style='text-align: center; color: #e74c3c;'>🏏 IPL Cricket Score Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 18px; color: #555;'>Predict the final innings score using custom ML models built from scratch with NumPy</p>", unsafe_allow_html=True)
st.markdown("---")

# SIDEBAR — MODEL SELECTION & INFO

with st.sidebar:
    st.header("⚙️ Settings")
    
    model_choice = st.selectbox(
        "Select Prediction Model:",
        ["Decision Tree (Best - R² 0.73)", "Linear Regression (R² 0.66)"]
    )
    
    st.markdown("---")
    st.header("📊 About")
    st.markdown("""
    This app uses **regression models built from scratch** using only NumPy:
    - **Linear Regression** (Normal Equation + Gradient Descent)
    - **Ridge Regression** (L2 Regularization)
    - **Lasso Regression** (L1 Regularization)
    - **Decision Tree** (Variance Reduction)
    
    Trained on **IPL 2008-2020** dataset.
    """)
    
    st.markdown("---")
    st.header("🎓 Project Info")
    st.markdown("""
    **Project:** Custom Regression Models  
    **Internship:** LaunchED Global  
    **Domain:** Machine Learning  
    """)

# MAIN CONTENT — INPUT FORM

col1, col2 = st.columns(2)

with col1:
    st.subheader("🏏 Team Selection")
    batting_team = st.selectbox('Batting Team', sorted(TEAMS))
    bowling_team = st.selectbox('Bowling Team', sorted(TEAMS))
    
    if batting_team == bowling_team:
        st.error("⚠️ Batting and Bowling teams must be different!")

with col2:
    st.subheader("📍 Venue")
    city = st.selectbox('City', sorted(CITIES))

st.markdown("---")
st.subheader("📊 Current Match Situation")

col3, col4, col5 = st.columns(3)

with col3:
    current_score = st.number_input('Current Score', min_value=0, max_value=300, value=80, step=1)

with col4:
    overs_completed = st.number_input('Overs Completed', min_value=5.0, max_value=19.5, value=10.0, step=1.0, format="%.1f")
    
with col5:
    wickets_fallen = st.number_input('Wickets Fallen', min_value=0, max_value=9, value=2, step=1)

col6, col7 = st.columns(2)

with col6:
    last_five_runs = st.number_input('Runs in Last 5 Overs', min_value=0, max_value=120, value=40, step=1)

with col7:
    last_five_wickets = st.number_input('Wickets in Last 5 Overs', min_value=0, max_value=10, value=1, step=1)

# PREDICTION LOGIC

st.markdown("---")

if st.button('🎯 PREDICT FINAL SCORE'):
    
    if batting_team == bowling_team:
        st.error("❌ Please select two different teams!")
    elif overs_completed < 5:
        st.warning("⚠️ Prediction is more accurate after at least 5 overs!")
    else:
        # Calculate derived features
        balls_bowled = int(overs_completed * 6)
        balls_left = 120 - balls_bowled
        wickets_left = 10 - wickets_fallen
        crr = (current_score * 6) / balls_bowled if balls_bowled > 0 else 0
        
        # Create input DataFrame
        input_data = pd.DataFrame({
            'batting_team': [batting_team],
            'bowling_team': [bowling_team],
            'city': [city],
            'current_score': [current_score],
            'balls_left': [balls_left],
            'wickets_left': [wickets_left],
            'crr': [crr],
            'last_five_runs': [last_five_runs],
            'last_five_wickets': [last_five_wickets]
        })
        
        # One-hot encode
        input_encoded = pd.get_dummies(input_data, columns=['batting_team', 'bowling_team', 'city'], drop_first=True)
        
        # Align columns with training data
        for col in feature_names:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        input_encoded = input_encoded[feature_names]
        input_encoded = input_encoded.astype(float)
        
        # Scale features
        input_scaled = scaler.transform(input_encoded.values)
        
        # Predict using selected model
        if "Decision Tree" in model_choice:
            prediction = dt_model.predict(input_scaled)[0]
        else:
            prediction = lr_model.predict(input_scaled)[0]
        
        # Ensure prediction makes sense
        prediction = max(prediction, current_score)
        prediction = int(round(prediction))
        
        runs_to_add = prediction - current_score
        
        # Display the prediction
        st.markdown(f"""
            <div class='prediction-box'>
                <h3>🏆 Predicted Final Score</h3>
                <div class='prediction-score'>{prediction}</div>
                <p style='font-size: 18px;'>Expected to score <b>{runs_to_add}</b> more runs in remaining <b>{balls_left}</b> balls</p>
                <p style='font-size: 14px; opacity: 0.9;'>Model: {model_choice}</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Display key stats
        st.markdown("### 📈 Match Statistics")
        col_a, col_b, col_c, col_d = st.columns(4)
        
        with col_a:
            st.markdown(f"""
                <div class='stat-box'>
                    <h4>Current Run Rate</h4>
                    <h2 style='color: #3498db;'>{crr:.2f}</h2>
                </div>
            """, unsafe_allow_html=True)
        
        with col_b:
            required_rate = (prediction - current_score) * 6 / balls_left if balls_left > 0 else 0
            st.markdown(f"""
                <div class='stat-box'>
                    <h4>Projected Run Rate</h4>
                    <h2 style='color: #2ecc71;'>{required_rate:.2f}</h2>
                </div>
            """, unsafe_allow_html=True)
        
        with col_c:
            st.markdown(f"""
                <div class='stat-box'>
                    <h4>Balls Remaining</h4>
                    <h2 style='color: #e67e22;'>{balls_left}</h2>
                </div>
            """, unsafe_allow_html=True)
        
        with col_d:
            st.markdown(f"""
                <div class='stat-box'>
                    <h4>Wickets in Hand</h4>
                    <h2 style='color: #9b59b6;'>{wickets_left}</h2>
                </div>
            """, unsafe_allow_html=True)
        
        st.balloons()

#Footer

st.markdown("---")
st.markdown("""
    <p style='text-align: center; color: #888; font-size: 14px;'>
        Built with ❤️ using <b>NumPy</b>, <b>Pandas</b>, and <b>Streamlit</b><br>
        All ML models implemented from scratch — No sklearn for training!
    </p>
""", unsafe_allow_html=True)