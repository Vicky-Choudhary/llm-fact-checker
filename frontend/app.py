

import json
import requests
import streamlit as st


BACKEND_URL = "http://localhost:8000/api/fact-check"

st.set_page_config(page_title="LLM Fact Checker", page_icon="🧐", layout="centered")

st.title("LLM-Powered Fact Checker")
st.write(
    "Paste a short news post or social media statement. "
    "The app will check it against trusted facts and classify it as True / False / Unverifiable."
)

user_text = st.text_area(
    "Enter a claim / statement:",
    height=150,
    placeholder='Example: "The Indian government has announced free electricity to all farmers starting July 2025."',
)

if st.button("Check Facts"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Contacting backend and checking facts..."):
            try:
                response = requests.post(
                    BACKEND_URL,
                    json={"text": user_text.strip()},
                    timeout=30,
                )
                if response.status_code != 200:
                    st.error(f"Backend error: {response.status_code} - {response.text}")
                else:
                    data = response.json()

                    # Top level verdict
                    st.subheader("Result")
                    st.markdown(f"**Verdict:** `{data.get('verdict', 'N/A')}`")

                    if "claim" in data:
                        st.markdown(f"**Extracted Claim:** `{data['claim']}`")

                    st.markdown("**Reasoning:**")
                    st.write(data.get("reasoning") or "No reasoning provided.")

                    # Evidence section
                    evidence = data.get("evidence", [])
                    if evidence:
                        st.markdown("**Evidence from trusted facts:**")
                        for i, ev in enumerate(evidence, start=1):
                            st.write(f"{i}. {ev}")
                    else:
                        st.info("No strong evidence found in the trusted fact base.")

                    
                    with st.expander("Show raw JSON response"):
                        st.code(json.dumps(data, indent=2, ensure_ascii=False), language="json")

                    # Simple feedback widget
                    st.write("---")
                    st.write("Was this helpful?")
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("👍 Yes"):
                            st.success("Thanks for your feedback!")
                    with col2:
                        if st.button("👎 No"):
                            st.info("Thanks! You can refine your query or update trusted facts.")
            except requests.RequestException as e:
                st.error(f"Failed to reach backend: {e}")
