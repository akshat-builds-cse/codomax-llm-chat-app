import os
import streamlit as st
from groq import Groq, APIError, RateLimitError
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Codomax AI Assistant", page_icon="🤖", layout="centered")
st.title("🤖 AI Chat Application")
st.caption("Codomax Internship — Module 03: LLM APIs & Application Development")

if not api_key:
    st.error("⚠️ GROQ_API_KEY missing! Please add it to your .env file or deployment secrets.")
    st.stop()

client = Groq(api_key=api_key)

with st.sidebar:
    st.header("⚙️ Model Settings")
    model_name = st.selectbox("Model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"])
    system_prompt = st.text_area(
        "Custom System Instructions",
        value="You are a helpful, concise, and accurate AI assistant.",
        height=100
    )
    temperature = st.slider("Temperature (Creativity)", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Max Tokens", 128, 2048, 512, 64)

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.total_tokens = 0
        st.rerun()

    st.divider()
    st.subheader("📊 API Usage & Cost")
    total_tokens = st.session_state.get("total_tokens", 0)
    est_cost = (total_tokens / 1_000_000) * 0.59
    st.metric("Total Tokens Used", f"{total_tokens:,}")
    st.caption(f"Estimated Cost: ${est_cost:.6f}")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask me anything..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    api_messages = [{"role": "system", "content": system_prompt}] + st.session_state.messages

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                response = client.chat.completions.create(
                    model=model_name,
                    messages=api_messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                reply = response.choices[0].message.content
                st.markdown(reply)

                st.session_state.messages.append({"role": "assistant", "content": reply})
                if response.usage:
                    st.session_state.total_tokens += response.usage.total_tokens

        except RateLimitError:
            st.error("Rate limit exceeded. Please wait a few seconds and try again.")
        except APIError as e:
            st.error(f"API Error: {e.message}")
        except Exception as e:
            st.error(f"Unexpected error: {str(e)}")
