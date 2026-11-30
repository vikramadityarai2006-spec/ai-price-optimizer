"""AI Price Optimizer — AI Model Cost & Performance Optimization Platform.

Run with:  streamlit run app.py
"""
import streamlit as st

navigation = st.navigation([
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon="📊", default=True),
    st.Page("pages/2_File_Analysis.py", title="File Analysis", icon="📄"),
    st.Page("pages/3_Smart_Recommendation.py", title="Smart Recommendation", icon="⭐"),
    st.Page("pages/4_Model_Comparison.py", title="Model Comparison", icon="⚖️"),
    st.Page("pages/5_Budget_Optimizer.py", title="Budget Optimizer", icon="🎯"),
    st.Page("pages/6_Settings.py", title="Settings", icon="⚙️"),
])
navigation.run()
