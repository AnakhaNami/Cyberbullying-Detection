import streamlit as st
import joblib
import base64

# -------------------- Load Model --------------------
model = joblib.load("model/bully_model.pkl")

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="Cyberbullying Prediction",
    layout="centered"
)

# -------------------- Background Image --------------------
def add_background(image_path):
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}

        /* Remove Streamlit header/footer */
        header {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}

        /* Remove top padding */
        .block-container {{
            padding-top: 0rem;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_background("assets/background.jpg")

# -------------------- CSS Styling --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

body {
    font-family: 'Poppins', sans-serif;
}

/* Main container */
.container {
    background-color: rgba(0, 0, 0, 0.55);
    backdrop-filter: blur(8px);
    padding: 45px;
    border-radius: 22px;
    max-width: 750px;
    margin: 80px auto;
}

/* Title */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    color: white;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #eaeaea;
    margin-bottom: 35px;
}

/* Output box */
.output-box {
    background-color: white;
    color: black;
    padding: 18px;
    border-radius: 14px;
    margin-top: 25px;
    text-align: center;
    font-size: 18px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# -------------------- UI --------------------
st.markdown('<div class="container">', unsafe_allow_html=True)

st.markdown('<div class="title">Cyberbullying Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Detect whether a sentence contains cyberbullying using Machine Learning</div>',
    unsafe_allow_html=True
)

sentence = st.text_input(
    "",
    placeholder="Type a sentence to analyze..."
)

# Center button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button("Check Sentence")

# -------------------- Prediction --------------------
if predict_btn:
    if sentence.strip() == "":
        st.warning("Please enter a sentence.")
    else:
        prediction = model.predict([sentence])[0]

        if prediction == 1:
            result = "🚨 This sentence contains cyberbullying."
        else:
            result = "✅ This sentence does NOT contain cyberbullying."

        st.markdown(
            f'<div class="output-box">{result}</div>',
            unsafe_allow_html=True
        )

st.markdown('</div>', unsafe_allow_html=True)
