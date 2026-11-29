"""AI Model File Analysis & Token Cost Comparison System.

Run with:  streamlit run app.py
"""
import streamlit as st

navigation = st.navigation([
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon="📊", default=True),
    st.Page("pages/2_File_Analysis.py", title="File Analysis", icon="📄"),
    st.Page("pages/3_Model_Comparison.py", title="Model Comparison", icon="🔍"),
    st.Page("pages/4_Model_Recommendation.py", title="Model Recommendation", icon="⭐"),
    st.Page("pages/5_Analytics.py", title="Analytics", icon="🧩"),
])
navigation.run()
