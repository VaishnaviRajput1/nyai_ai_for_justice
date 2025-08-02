import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from rake_nltk import Rake

# Load the dataset
bail_cases_df = pd.read_csv('bail_cases.csv')

# Ensure Case ID is a string for comparison
bail_cases_df['Case ID'] = bail_cases_df['Case ID'].astype(str)

# Preprocessing
le_gender = LabelEncoder().fit(bail_cases_df['Client Gender'])
le_health = LabelEncoder().fit(bail_cases_df['Client Health'])
le_history = LabelEncoder().fit(bail_cases_df['Criminal History'])
le_location = LabelEncoder().fit(bail_cases_df['Location'])

# Severity mapping
severity_mapping = {"Low": 1, "Medium": 2, "High": 3, "Unknown": 0}

# Crime type mapping
crime_type_mapping = {
    "Property Disputes": 3,
    "Matrimonial Disputes": 3,
    "Motor Vehicle Accidents": 2,
    "Consumer Protection Cases": 2,
    "Minor Theft Cases": 1,
    "Traffic Violations": 1
}

def calculate_priority_score(row):
    """Calculates priority score for bail cases."""
    weights = {
        'severity': 4, 'crime_type': 3, 'health': 2, 'backlog': 1,
        'criminal_history': 3, 'location': 1, 'gender': 2, 'age': 2
    }
    
    client_health = le_health.transform([row['Client Health']])[0]
    criminal_history = le_history.transform([row['Criminal History']])[0]
    location = le_location.transform([row['Location']])[0]
    
    scores = {
        'severity': severity_mapping.get(row['Severity'], 0) * weights['severity'],
        'health': client_health * weights['health'],
        'backlog': float(row['Court Backlog']) / 1000 * weights['backlog'],
        'criminal_history': criminal_history * weights['criminal_history'],
        'location': location * weights['location'],
        'crime_type': crime_type_mapping.get(row['Crime Type'], 0) * weights['crime_type'],
        'gender': (1 if row['Client Gender'] == 'Female' else 0) * weights['gender'],
        'age': (1 if float(row['Client Age']) >= 60 else 0) * weights['age']
    }
    
    raw_score = sum(scores.values())
    return np.clip((raw_score / 25) * 100, 1, 100), scores

def get_priority_category(score):
    if score >= 70:
        return "High Priority", "red"
    elif 40 <= score < 70:
        return "Medium Priority", "orange"
    else:
        return "Low Priority", "green"

def summarize_text(text):
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LsaSummarizer()
    summary = summarizer(parser.document, 3)
    return " ".join(str(sentence) for sentence in summary)

def extract_keywords(text):
    rake = Rake()
    rake.extract_keywords_from_text(text)
    return ', '.join(rake.get_ranked_phrases()[:10])

def bail_case_app():
    st.set_page_config(layout="wide")
    st.title("NyAI Portal: Case Priority Detection System & NyAI Bot")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        case_id = st.sidebar.text_input("Enter Case ID")
        filter_priority = st.sidebar.selectbox("Filter by Priority", ["None", "High Priority", "Medium Priority", "Low Priority"])
        
        if filter_priority != "None":
            filtered_cases = bail_cases_df.copy()
            filtered_cases["Priority Score"], _ = zip(*filtered_cases.apply(calculate_priority_score, axis=1))
            filtered_cases["Priority Category"] = filtered_cases["Priority Score"].apply(lambda x: get_priority_category(x)[0])
            st.write(filtered_cases[filtered_cases["Priority Category"] == filter_priority])
        
        elif st.sidebar.button("Open Case"):
            if case_id in bail_cases_df['Case ID'].values:
                case_row = bail_cases_df[bail_cases_df['Case ID'] == case_id].iloc[0]
                priority_score, score_factors = calculate_priority_score(case_row)
                priority_category, color = get_priority_category(priority_score)
                
                st.markdown(f"""<h3>Case Details</h3>
                    <p><strong>Case ID:</strong> {case_row['Case ID']}</p>
                    <p><strong>Case Name:</strong> {case_row['Case Name']}</p>
                    <p><strong>Crime Type:</strong> {case_row['Crime Type']}</p>
                    <p><strong>Severity:</strong> {case_row['Severity']}</p>
                    <p><strong>Client Age:</strong> {case_row['Client Age']}</p>
                    <p><strong>Client Gender:</strong> {case_row['Client Gender']}</p>
                    <p><strong>Client Health:</strong> {case_row['Client Health']}</p>
                    <p><strong>Criminal History:</strong> {case_row['Criminal History']}</p>
                    <p><strong>Location:</strong> {case_row['Location']}</p>
                    <p><strong>Bail Amount:</strong> {case_row['Bail Amount']}</p>
                    <p><strong>Court Backlog:</strong> {case_row['Court Backlog']}</p>
                    """, unsafe_allow_html=True)
                
                st.markdown(f'<div style="padding: 20px; border-radius: 5px; background-color: {color}; color: white; font-size: 24px; font-weight: bold; text-align: center;">Priority Score: {round(priority_score, 2)} ({priority_category})</div>', unsafe_allow_html=True)

                st.info(f"This case is classified as **{priority_category}** based on multiple risk factors:")
                st.info("❓ **How is Priority Score Calculated?**\n\n- Severity of crime (+3 per level)\n- Client health condition (+2 if critical)\n- Court backlog (-1 per 1000 cases)\n- Criminal history (-2 if significant)\n- Location factor (+1)\n- Type of crime (+3 if serious)\n- Gender sensitivity (+2 if female)\n- Age consideration (+2 if elderly)")
                
                plt.figure(figsize=(8, 4))
                plt.bar(score_factors.keys(), score_factors.values(), color='lightblue')
                plt.ylabel('Contribution to Priority Score')
                plt.xticks(rotation=45)
                plt.title('Factors Affecting Priority Score')
                st.pyplot(plt)
    
    st.sidebar.markdown("## Upload Legal Document for Analysis")
    uploaded_file = st.sidebar.file_uploader("Upload a text file", type=["txt"])
    if uploaded_file is not None:
        text = uploaded_file.read().decode("utf-8")
        st.sidebar.markdown("### Summary of Document")
        st.sidebar.write(summarize_text(text))
        st.sidebar.markdown("### Keywords Extracted")
        st.sidebar.write(extract_keywords(text))
    
    components.html('''
    <script src="https://www.gstatic.com/dialogflow-console/fast/messenger/bootstrap.js?v=1"></script>
    <df-messenger
      intent="WELCOME"
      chat-title="NyAIGPT"
      agent-id="0bbffe94-8d63-4e3c-8541-7ec413bc1063"
      language-code="en"
    ></df-messenger>
    ''', height=500)

if __name__ == "__main__":
    bail_case_app()