import streamlit as st
import pandas as pd
import numpy as np
import cv2
import pytesseract
import nltk
import re
import random

from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from nltk.sentiment import SentimentIntensityAnalyzer

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="LearnLens AI",
    page_icon="📚",
    layout="wide"
)
# ---------------- PROFESSIONAL DESIGN ----------------
if page == "Dashboard":

    st.markdown("""
    <div class="welcome-banner">
        <h1>Welcome to LearnLens AI 👋</h1>
        <p style="font-size:20px;">
            A smarter way to learn and grow.
        </p>
        <p style="font-size:16px;">
            Your personalized AI-powered learning assistant.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Your Learning Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("📚 AI Features", "5")
    col2.metric("🎯 Learning Support", "Personalized")
    col3.metric("📝 Quiz Generator", "Available")

    st.divider()

    st.subheader("Explore Your Learning Tools")
    st.write("Choose a learning area to explore:")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="feature-card">
            <h3>📊 Performance Analysis</h3>
            <p>Understand your quiz scores and identify
            areas where you need improvement.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
            <h3>💬 Sentiment Analysis</h3>
            <p>Analyze student feedback and understand
            the learning experience.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
            <h3>🎯 Personalized Recommendations</h3>
            <p>Get useful study suggestions based
            on your learning performance.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-card">
            <h3>🖼️ Image Processing (OCR)</h3>
            <p>Extract text from textbook and
            question images.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
            <h3>📝 MCQ Generator</h3>
            <p>Create practice questions from
            your uploaded study material.</p>
        </div>
        """, unsafe_allow_html=True)



# ---------------- INITIAL SETUP ----------------

@st.cache_resource
def setup_ai():
    nltk.download("vader_lexicon", quiet=True)

    analyzer = SentimentIntensityAnalyzer()

    data = {
        "quiz_score": [35, 45, 50, 60, 75, 85, 90, 40, 55, 95],
        "attempts": [1, 2, 1, 3, 2, 1, 2, 1, 3, 1],
        "practice_completed": [0, 0, 1, 1, 1, 1, 1, 0, 0, 1],
        "needs_support": [1, 1, 1, 0, 0, 0, 0, 1, 1, 0]
    }

    df = pd.DataFrame(data)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(
        df[["quiz_score", "attempts", "practice_completed"]],
        df["needs_support"]
    )

    return model, analyzer


model, sentiment_analyzer = setup_ai()

# ---------------- SENTIMENT ANALYSIS ----------------

def analyze_feedback(feedback):
    scores = sentiment_analyzer.polarity_scores(feedback)
    compound = scores["compound"]

    if compound >= 0.05:
        return "Positive"
    elif compound <= -0.05:
        return "Negative"
    return "Neutral"


# ---------------- OCR FUNCTION ----------------

def extract_text_from_image(image):
    image_array = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    text = pytesseract.image_to_string(gray)

    return text.strip()


# ---------------- MCQ GENERATOR ----------------

def generate_mcqs(text, number):
    keywords = [
        "TPM", "Secure Boot", "USB Killer", "BadUSB",
        "BIOS", "UEFI", "malware", "encryption",
        "digital signatures", "physical hardening"
    ]

    sentences = re.split(r"[.!?\n]+", text)
    questions = []

    for sentence in sentences:
        sentence = sentence.strip()

        if len(sentence.split()) < 5:
            continue

        answer = next(
            (word for word in keywords
             if word.lower() in sentence.lower()),
            None
        )

        if not answer:
            continue

        question = re.sub(
            re.escape(answer),
            "________",
            sentence,
            count=1,
            flags=re.IGNORECASE
        )

        distractors = [
            word for word in keywords
            if word.lower() != answer.lower()
        ]

        options = random.sample(
            distractors,
            min(3, len(distractors))
        )

        options.append(answer)
        random.shuffle(options)

        correct_letter = "ABCD"[options.index(answer)]

        formatted = f"**Q{len(questions)+1}. {question}**\n\n"

        for i, option in enumerate(options):
            formatted += f"{'ABCD'[i]}) {option}\n\n"

        formatted += f"Correct Answer: {correct_letter}) {answer}"

        questions.append(formatted)

        if len(questions) >= number:
            break

    if not questions:
        return "No suitable questions found. Try another image."

    return "\n\n---\n\n".join(questions)


# ---------------- SIDEBAR ----------------

st.sidebar.title("📚 LearnLens AI")
st.sidebar.caption("Your Personalized AI Learning Assistant")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Performance Analysis",
        "Study Material & MCQs"
    ]
)

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #123D2B, #246B4B);
        padding: 40px;
        border-radius: 18px;
        margin-bottom: 25px;
    ">
        <h1 style="color: white !important; font-size: 34px;">
            Welcome to LearnLens AI 👋
        </h1>
        <p style="color: white !important; font-size: 19px;">
            Learn smarter. Understand better. Improve every day.
        </p>
        <p style="color: #E8F5EC !important; font-size: 16px;">
            Your personalized AI-powered learning assistant.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Your Learning Dashboard")
    st.write("Explore your AI learning tools below.")

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Features", "5")
    col2.metric("Learning Support", "Personalized")
    col3.metric("Quiz Generator", "Available")

    st.divider()

    st.subheader("Explore LearnLens AI")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Performance Analysis")
        st.write("Analyze quiz scores and identify learning difficulties.")

        st.markdown("### 💬 Sentiment Analysis")
        st.write("Understand student feedback and learning experience.")

        st.markdown("### 🎯 Personalized Recommendations")
        st.write("Receive suggestions based on learning performance.")

    with col2:
        st.markdown("### 🖼️ Image Processing")
        st.write("Extract text from uploaded study material.")

        st.markdown("### 📝 MCQ Generator")
        st.write("Generate practice questions from your study material.")

# ---------------- PERFORMANCE ANALYSIS ----------------

elif page == "Performance Analysis":

    st.title("📊 Student Performance Analysis")

    topic = st.selectbox(
        "Select your topic",
        [
            "Artificial Intelligence",
            "Python Programming",
            "Machine Learning",
            "Computer Vision"
        ]
    )

    score = st.number_input(
        "Quiz Score",
        min_value=0,
        max_value=100,
        value=50
    )

    attempts = st.number_input(
        "Number of Attempts",
        min_value=1,
        value=1
    )

    practice = st.radio(
        "Have you completed practice?",
        ["Yes", "No"]
    )

    feedback = st.text_area(
        "Describe your learning experience"
    )

    if st.button("Analyze My Performance"):

        practice_value = 1 if practice == "Yes" else 0

        student = pd.DataFrame({
            "quiz_score": [score],
            "attempts": [attempts],
            "practice_completed": [practice_value]
        })

        prediction = model.predict(student)[0]
        sentiment = analyze_feedback(feedback) if feedback.strip() else "Not provided"

        st.subheader("Your Performance Report")
        st.write("**Selected Topic:**", topic)
        st.write("**Quiz Score:**", f"{score}/100")
        st.write("**Feedback Sentiment:**", sentiment)

        if prediction == 1:
            st.warning("You may need additional learning support.")
        else:
            st.success("Your performance looks good!")

        st.subheader("Personalized Recommendations")

        recommendations = []

        if score < 60:
            recommendations.append("Revise the basic concepts.")

        if practice == "No":
            recommendations.append("Complete more practice questions.")

        if sentiment == "Negative":
            recommendations.append(
                "Try simple explanations and examples."
            )
        elif sentiment == "Positive":
            recommendations.append(
                "Keep learning and explore advanced topics."
            )

        if not recommendations:
            recommendations.append(
                "Continue practicing to improve further."
            )

        for item in recommendations:
            st.write("✅", item)


# ---------------- IMAGE PROCESSING AND MCQS ----------------

elif page == "Study Material & MCQs":

    st.title("🖼️ Study Material & MCQ Generator")

    uploaded_image = st.file_uploader(
        "Upload your textbook or question image",
        type=["png", "jpg", "jpeg"]
    )

    number = st.number_input(
        "Number of MCQs",
        min_value=1,
        max_value=20,
        value=10
    )

    if uploaded_image:

        image = Image.open(uploaded_image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Study Material",
            use_container_width=True
        )

        if st.button("Extract Text and Generate MCQs"):

            with st.spinner("Processing your study material..."):

                extracted_text = extract_text_from_image(image)

                if extracted_text:

                    st.subheader("Extracted Text")
                    st.text_area(
                        "OCR Output",
                        extracted_text,
                        height=250
                    )

                    st.subheader("Generated MCQs")

                    quiz = generate_mcqs(
                        extracted_text,
                        int(number)
                    )

                    st.markdown(quiz)

                else:
                    st.warning(
                        "No readable text found. Try another image."
                    )

st.sidebar.divider()
st.sidebar.caption("LearnLens AI | AI-Powered Learning Assistant")
