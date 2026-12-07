import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


def get_groq_api_key() -> str | None:
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    return os.getenv("GROQ_API_KEY")


api_key = get_groq_api_key()

st.set_page_config(page_title="Groq AI Generator", page_icon="⚡")
st.title("⚡ AI Content Generator")

if not api_key:
    st.error(
        "Missing `GROQ_API_KEY`. Add it to `.streamlit/secrets.toml` or `.env` locally, "
        "or to Streamlit Community Cloud **App settings → Secrets**."
    )
    st.stop()

client = Groq(api_key=api_key)

model = st.selectbox(
    "Choose a Groq Free-Tier Model:",
    options=[
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ],
    index=0,
)

system_role = st.text_input(
    "System Instruction (Optional):",
    value="You are a helpful, concise AI generator.",
)
prompt = st.text_area(
    "Enter your prompt:",
    height=150,
    placeholder="Write a blog intro about renewable energy...",
)

if st.button("Generate", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt first.")
    else:
        with st.spinner("Generating..."):
            try:
                stream = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_role},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                    max_tokens=1024,
                    stream=True,
                )

                def stream_parser():
                    for chunk in stream:
                        content = chunk.choices[0].delta.content
                        if content:
                            yield content

                st.subheader("Generated Output:")
                st.write_stream(stream_parser())

            except Exception as e:
                st.error(f"API error: {e}")
