import logging
import streamlit as st
import requests

logger = logging.getLogger(__name__)

API_URL = "http://localhost:8000/api/summarize"

st.title = ("Langchain Summarizer with Groq")
st.write("Summarize Youtube videos or websites using LLMs (Gemma, Mixtral, LLaMA3) and Langchain. Choose output language and summary length.")

with st.form("summary_form"):
    groq_api_key = st.text_input("Groq API Key", type = "password")
    url = st.text_input("URL (Youtube or Website)")
    model_choice = st.selectbox("Select model", ["gemma2-9b-it","Mixtral-8x7b-Instruct","LLaMA3-8b-Instruct"])
    length_choice = st.radio("Summary Length",["short","medium","long"], index =1)
    output_lang = st.text_input("Output Language (e.g., English, Hindi, Telugu)", value = "English")
    submitted = st.form_submit_button("Summarize")

if submitted:
    with st.spinner("Summarizing...."):
        resp = requests.post(API_URL, json ={
            "groq_api_key": groq_api_key,
            "url": url,
            "model_choice": model_choice,
            "length_choice": length_choice,
            "output_lang": output_lang
        })
        logger.info(f"{resp}")
        if resp.status_code == 200:
            out = resp.json()
            logger.info(f"{out}")
            st.markdown(out['result']['summary'])
        else:
            st.error("Server error.")
