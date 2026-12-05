"""
app.py - Homework 3, Part 2: web-attack detector (Streamlit)

Paste an HTTP request, URL, query string or log line and the app says
whether it looks like an attack payload or normal (benign) traffic.
The model is my own fine-tuned checkpoint, loaded from the Hugging Face Hub.
"""

import os

import streamlit as st
from transformers import pipeline

PATCH = "v1"
STUDENT_ID = "YOUR_STUDENT_ID"                      # <- change to your student ID
MODEL_ID = "Claudeface/web-attack-detector"   # <- change to your Hub repo id
MAX_CHARS = 5000        # longer input is cut before it reaches the model
MAX_TOKENS = 512        # same token limit used in fine-tuning
LOW_CONFIDENCE = 0.70   # below this the result is shown with a caution

# Plain-language meaning of each model label
LABEL_INFO = {
    "payload": {
        "headline": "Likely web attack",
        "advice": "The text matches attack patterns such as SQL injection, XSS, command "
                  "injection or path traversal. Block the request or send it for review.",
    },
    "benign": {
        "headline": "Looks like normal traffic",
        "advice": "No attack pattern was found. The request can be handled as usual.",
    },
}

# Quick test inputs for the drop-down
EXAMPLES = {
    "(type or paste your own)": "",
    "SQL injection in a query string": "GET /products.php?id=1' UNION SELECT username,password FROM users-- HTTP/1.1",
    "Cross-site scripting (XSS)": "/search?q=<script>alert(document.cookie)</script>",
    "Path traversal": "GET /download?file=../../../../etc/passwd HTTP/1.1",
    "Normal search request": "GET /search?q=running+shoes&page=2 HTTP/1.1",
    "Normal web server log line": '203.0.113.7 - - [05/Dec/2026:10:15:32 +0800] "GET /index.html HTTP/1.1" 200 5320',
}


def get_hf_token():
    """Return the Hugging Face token from Streamlit secrets, or from the environment when run locally.

    Returns:
        str or None: the token, or None if it is not set (fine for a public model repo).
    """
    try:
        # load_if_toml_exists() checks quietly, so no red "No secrets found" box on a local run
        if st.secrets.load_if_toml_exists():
            return st.secrets.get("HF_TOKEN")
    except Exception:
        pass
    return os.environ.get("HF_TOKEN")


@st.cache_resource(show_spinner="Loading the fine-tuned model from the Hugging Face Hub ...")
def load_classifier():
    """Load the fine-tuned model once and keep it in memory between page reruns.

    Returns:
        transformers text-classification pipeline running on CPU.
    """
    return pipeline(
        "text-classification",
        model=MODEL_ID,
        device="cpu",
        model_kwargs={"low_cpu_mem_usage": False},
        token=get_hf_token(),
    )


def prepare_input(text):
    """Clean the user's text and cut it if it is too long.

    Args:
        text: raw text from the input box.

    Returns:
        tuple (cleaned text, True if it was shortened).
    """
    text = text.strip()
    if len(text) > MAX_CHARS:
        return text[:MAX_CHARS], True
    return text, False


def classify(classifier, text):
    """Run the model on one input.

    Args:
        classifier: the loaded pipeline.
        text: cleaned input text.

    Returns:
        dict with "label" (payload or benign) and "confidence" (0 to 1).
    """
    result = classifier(text, truncation=True, max_length=MAX_TOKENS)[0]
    return {"label": result["label"], "confidence": float(result["score"])}


def show_result(result):
    """Show the prediction as a plain label, a percentage and what to do next."""
    info = LABEL_INFO.get(result["label"], {"headline": result["label"], "advice": ""})
    message = f"**{info['headline']}** - confidence {result['confidence']:.1%}"
    if result["label"] == "payload":
        st.error(message)
    else:
        st.success(message)
    st.write(info["advice"])
    if result["confidence"] < LOW_CONFIDENCE:
        st.warning("The model is not very sure about this one. Please check it manually.")


def main():
    """Build the page and handle one classification request."""
    print(f"Patch {PATCH} - Homework 3 web-attack detector")  # shows in the terminal / cloud logs

    st.set_page_config(page_title="Web-Attack Detector")
    st.title("Web-Attack Detector")
    st.write(f"**Student ID:** {STUDENT_ID}")
    st.info("Teaching prototype for a university assignment - not a production security control.")

    try:
        classifier = load_classifier()
    except Exception as err:  # wrong repo id, network issue, missing token ...
        st.error(f"Could not load the model '{MODEL_ID}'. Please check the repo id and the "
                 f"HF_TOKEN secret.\n\nDetails: {err}")
        st.stop()

    choice = st.selectbox("Try an example", list(EXAMPLES))
    text = st.text_area("Request or log text", value=EXAMPLES[choice], height=150,
                        placeholder="e.g. GET /login.php?user=admin' OR '1'='1 HTTP/1.1")

    if st.button("Check", type="primary"):
        cleaned, was_cut = prepare_input(text)
        if not cleaned:
            st.warning("Please enter some request or log text first.")
            return
        if was_cut:
            st.info(f"The input was longer than {MAX_CHARS:,} characters, so only the first "
                    f"{MAX_CHARS:,} were checked.")
        try:
            result = classify(classifier, cleaned)
        except Exception as err:
            st.error(f"Something went wrong while checking this text: {err}")
            return
        show_result(result)

    st.caption(f"Patch {PATCH} | Model: {MODEL_ID}")


if __name__ == "__main__":
    main()
