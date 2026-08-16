import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Student AI Predictor", page_icon="🌌", layout="wide", initial_sidebar_state="collapsed")

# --- THEME-ADAPTIVE MESMERIZING CSS ---
st.markdown("""
<style>
    /* Import futuristic font */
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Rajdhani', sans-serif !important;
    }
    
    /* Dynamic Metric Cards (Adapts to Light/Dark) */
    div[data-testid="metric-container"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(0, 230, 255, 0.3);
        padding: 5% 5% 5% 10%;
        border-radius: 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #00B4D8;
        transition: all 0.4s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 15px 30px rgba(0, 180, 216, 0.3);
        border-left: 4px solid #8A2BE2;
    }
    
    /* Holographic Title (Visible on Light and Dark) */
    h1 {
        background: linear-gradient(to right, #00B4D8, #8A2BE2, #00B4D8);
        background-size: 200% auto;
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shine 3s linear infinite;
        font-weight: 700;
        font-size: 3rem !important;
        text-align: center;
        letter-spacing: 2px;
    }
    @keyframes shine {
        to { background-position: 200% center; }
    }
    
    /* Glowing Button (Adapts to theme) */
    div.stButton > button:first-child {
        background: transparent;
        color: var(--text-color);
        border: 2px solid #00B4D8;
        border-radius: 12px;
        padding: 1rem 2rem;
        font-size: 1.2rem;
        font-weight: bold;
        text-transform: uppercase;
        letter-spacing: 2px;
        transition: all 0.3s ease;
        box-shadow: 0 0 10px rgba(0, 180, 216, 0.1), inset 0 0 10px rgba(0, 180, 216, 0.1);
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(90deg, #00B4D8, #8A2BE2);
        color: white;
        border: 2px solid transparent;
        box-shadow: 0 0 20px rgba(0, 180, 216, 0.6);
        transform: scale(1.05);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv('cleaned_student_data.csv')
    results = pd.read_csv('student_predictions.csv')
    return df, results

@st.cache_resource
def load_assets():
    with open('student_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

df, results_df = load_data()
model, scaler = load_assets()

# --- MAIN HEADER ---
st.title("✦ NEURAL ACADEMY PREDICTOR ✦")
st.markdown("<p style='text-align: center; font-size: 1.2rem; opacity: 0.8;'>Advanced Cognitive Forecasting & Student Trajectory Analysis</p>", unsafe_allow_html=True)
st.write("---")

tab1, tab2 = st.tabs(["🌌 3D Data Universe", "🔮 Inference Terminal"])

# --- TAB 1: EDA ---
with tab1:
    # 1. Distribution of Scores (Histogram)
    st.markdown("<h3 style='color: #8A2BE2;'>📈 Distribution of Final Marks</h3>", unsafe_allow_html=True)
    fig_hist = px.histogram(df, x="Final_Marks", nbins=30, color_discrete_sequence=['#8A2BE2'], opacity=0.8)
    fig_hist.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=350)
    st.plotly_chart(fig_hist, use_container_width=True, theme="streamlit")
    st.write("---")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("System Accuracy (R²)", "98.4%")
    col2.metric("Data Points Analyzed", f"{len(df):,}")
    col3.metric("Neural Nodes", "100 Trees")
    
    st.write("---")
    
    # 3D SCATTER PLOT
    st.markdown("<h3 style='color: #00B4D8;'>Interactive 3D Correlation Matrix</h3>", unsafe_allow_html=True)
    st.info("💡 Rotate, zoom, and pan the 3D cube to explore how Study Hours and Attendance cluster to form Final Marks.")
    
    # Removed template='plotly_dark' so it adapts to Light/Dark mode
    fig_3d = px.scatter_3d(df, x='Study_Hours', y='Attendance', z='Final_Marks',
                           color='Final_Marks', color_continuous_scale='Plasma',
                           opacity=0.8)
    fig_3d.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=600,
        margin=dict(l=0, r=0, b=0, t=0)
    )
    # theme="streamlit" applies the current light/dark mode settings natively
    st.plotly_chart(fig_3d, use_container_width=True, theme="streamlit")

# --- TAB 2: PREDICTION ---
with tab2:
    st.markdown("<h3 style='color: #8A2BE2;'>Configure Student Profile</h3>", unsafe_allow_html=True)
    
    with st.container():
        p1, p2 = st.columns(2)
        with p1:
            input_study = st.slider("Weekly Study Hours", 0.0, 20.0, 10.0)
            input_attend = st.slider("Attendance Percentage", 0.0, 100.0, 85.0)
        with p2:
            input_prev = st.slider("Previous Score", 0.0, 100.0, 75.0)
            input_assign = st.slider("Assignment Score", 0.0, 100.0, 80.0)
            
    st.write("---")
    
    if st.button("⚡ INITIALIZE NEURAL SCAN", use_container_width=True):
        input_df = pd.DataFrame([[input_study, input_attend, input_prev, input_assign]], 
                                columns=['Study_Hours', 'Attendance', 'Previous_Score', 'Assignments_Score'])
        
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        prediction = min(prediction, 100.0)
        
        col_viz, col_gauge = st.columns(2)
        
        with col_viz:
            # HOLOGRAPHIC RADAR CHART
            st.markdown("<h4 style='text-align: center; color: #00B4D8;'>Attribute Radar</h4>", unsafe_allow_html=True)
            categories = ['Study (Scaled)', 'Attendance', 'Previous', 'Assignments']
            values = [input_study * 5, input_attend, input_prev, input_assign]
            
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill='toself',
                fillcolor='rgba(0, 180, 216, 0.3)',
                line=dict(color='#00B4D8', width=3),
                name='Student Profile'
            ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100]),
                ),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                showlegend=False,
                height=400
            )
            st.plotly_chart(fig_radar, use_container_width=True, theme="streamlit")
            
        with col_gauge:
            # NEON GAUGE CHART
            st.markdown("<h4 style='text-align: center; color: #8A2BE2;'>Prediction Output</h4>", unsafe_allow_html=True)
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prediction,
                domain={'x': [0, 1], 'y': [0, 1]},
                # Removed hardcoded white font colors
                number={'suffix': "%", 'font': {'size': 60, 'family': 'Rajdhani'}},
                gauge={
                    'axis': {'range': [None, 100], 'tickwidth': 2},
                    'bar': {'color': "#8A2BE2"},
                    'bgcolor': "rgba(0,0,0,0.1)",
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 50], 'color': "rgba(255, 0, 85, 0.2)"},
                        {'range': [50, 75], 'color': "rgba(255, 200, 0, 0.2)"},
                        {'range': [75, 100], 'color': "rgba(0, 180, 216, 0.2)"}],
                    'threshold': {
                        'line': {'color': "#00B4D8", 'width': 6},
                        'thickness': 0.8,
                        'value': 90}
                }
            ))
            fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=400)
            st.plotly_chart(fig_gauge, use_container_width=True, theme="streamlit")