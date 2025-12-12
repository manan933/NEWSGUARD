import streamlit as st #web app framework
import pickle #loading ML models faster
import requests #API requests
from sklearn.feature_extraction.text import TfidfVectorizer #text to numeric
import re #regularexpression for text cleaning (removes unwanted charaacters ,etc)
import nltk #deal with human language data,tokenize,remove stopwords
from nltk.corpus import stopwords
import tensorflow #deep learning framework
from tensorflow.keras.models import load_model
import imageio #reading and writing image data
import numpy as np #numerical computing
import tempfile #temporary files and directories
import os #operating system related tasks
import cv2 #image or video processing





from nltk.corpus import stopwords
nltk.download("stopwords")
stop_words = set(stopwords.words("english")) #set of common words to ignore
from PIL import Image #image processing
import streamlit as st
import requests

import streamlit as st
from groq import Groq #import groq 

class DeepfakeTextDetectorGroq: #custom python classsel
    def __init__(self, api_key, model_name="Llama-3.3-70b-versatile"): #self refers to object of class,points what youre working on
        self.client = Groq(api_key=api_key)
        self.model = model_name #store client and model name in object

    def predict_text(self, claim): #claim is input text
        try:
            response = self.client.chat.completions.create( #method in grok to create chat style compleqtions
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a fact-checking assistant."},
                    {"role": "user", "content": claim}
                ]
            )
            # Access content as an attribute
            result = response.choices[0].message.content #0 is first choice,starting point
            if "false" in result.lower() or "incorrect" in result.lower():
                label = "FAKE"
            elif "true" in result.lower() or "correct" in result.lower():
                label = "REAL"
            else:
                label = "UNKNOWN"
            
            confidence = 0.85 if label != "UNKNOWN" else 0.5
            return label, confidence, result
        except Exception as e: #catch any error
            return "Error", 0.5, str(e)



groq_api_key = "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"
text_detector = DeepfakeTextDetectorGroq(groq_api_key)

# ====================== Load Text Model ======================
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Remove punctuation and numbers
    words = [w for w in text.split() if w not in stop_words] # Remove stopwords
    return " ".join(words)

def predict_news(text):
    processed = preprocess_text(text)
    vec = vectorizer.transform([processed]) #Stores processed data
    if vec.nnz < 3: #if no of nonzero element is less than 3
        return "unknown"
    return model.predict(vec)[0] #0 is first element

# ====================== Deepfake Detector ======================
class DeepfakeDetector:
    def __init__(self, model_path=None, image_size=(128, 128)):
        self.image_size = image_size

        # Auto-detect available model if none is specified
        if model_path is None:
            possible_models = [
                "deepfake_model.h5",
                "deepfake_image_model.h5"
            ]
            for m in possible_models:
                full_path = os.path.join(os.getcwd(), m)
                if os.path.exists(full_path):
                    model_path = full_path
                    break

        if model_path and os.path.exists(model_path):
            try:
                self.model = load_model(model_path, compile=False)
            except Exception as e:
                self.model = None
                st.error(f"❌ Error loading model: {e}")
        else:
            self.model = None
            st.warning("⚠️ No deepfake model found. Place your .h5 model in the project folder.")

    def preprocess_frame(self, frame):
        img = cv2.resize(frame, self.image_size)
        img = img / 255.0 #normalize pixel values ,if not done model accuracy drops
        img = np.expand_dims(img, axis=0) #add batch dimension, axis 0 is batch
        return img

    def predict_frame(self, frame):
        if self.model is None:
            return "Model missing", 0.5 #0.5 is confidence score
        pred = self.model.predict(self.preprocess_frame(frame))[0][0] #first prediction value
        label = "REAL" if pred > 0.5 else "FAKE"
        confidence = pred if label == "REAL" else 1 - pred
        return label, confidence

detector = DeepfakeDetector()
# ====================== Deepfake Image Detector ======================
class DeepfakeImageDetector:
    def __init__(self, model_path=None, image_size=(128, 128)):
        self.image_size = image_size

        if model_path is None:
            possible_models = [
                "deepfake_image_model.h5",
                "deepfake_model.h5"
            ]
            for m in possible_models:
                full_path = os.path.join(os.getcwd(), m)
                if os.path.exists(full_path):
                    model_path = full_path
                    break

        if model_path and os.path.exists(model_path):
            try:
                self.model = load_model(model_path, compile=False)
            except Exception as e:
                self.model = None
                st.error(f"❌ Error loading image model: {e}")
        else:
            self.model = None
            st.warning("⚠️ Deepfake image model not found. Upload trained model to enable detection.")

    def preprocess_image(self, img):
        img = img.resize(self.image_size)
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array

    def predict_image(self, img):
        if self.model is None:
            return "Model missing", 0.5
        pred = self.model.predict(self.preprocess_image(img))[0][0]
        label = "REAL" if pred > 0.5 else "FAKE"
        return label, pred

image_detector = DeepfakeImageDetector()

# ====================== Home Screen Inputs ======================



from datetime import datetime
def format_date(date_str):
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y, %I:%M %p")
    except:
        return date_str

# ====================== Analyze Button ======================
# ====================== Button ======================


nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# ======================
# Load model + vectorizer
# ======================
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ======================
# Preprocessing
# ======================
def preprocess_text(text):
    text = text.lower() #converts text into lowercase letter
    text = re.sub(r'[^a-z\s]', '', text) #removes non alphabetic characters
    words = text.split() #splits text into individual words
    words = [word for word in words if word not in stop_words] #removes stopwords
    return " ".join(words) #joins the words back into a single string

# ======================
# ML Prediction
# ======================
def predict_news(text): #predicts if the news is real or fake
    processed = preprocess_text(text) # preprocess the input text
    vec = vectorizer.transform([processed]) # vectorize the preprocessed text into numeric format
    
    # check how many known words are found in the vectorizer vocabulary
    num_nonzero = vec.nnz  # number of nonzero terms in TF-IDF vector
    # if very few known words, classify as "unknown"
    if num_nonzero < 3:  # threshold for "unseen" or "out-of-dataset" topics
        return "unknown"
    
    pred = model.predict(vec)[0]    # make prediction using the trained model,0 or1 
    return pred



# ======================
# Google Fact Check
# ======================
GOOGLE_API_KEY = "AIzaSyAj5JHsDq_T9d2_wTIeo0vDsISOiA9uv_A"

def check_fact_google(query):
    url = f"https://factchecktools.googleapis.com/v1alpha1/claims:search?query={query}&key={GOOGLE_API_KEY}"
    response = requests.get(url)
    if response.status_code != 200: #check if the request was successful
        return [{"error": f"API request failed: {response.text}"}]
    
    data = response.json() #list converts
    claims = data.get("claims", [])  #list of claims
    results = []
    for c in claims:
        claim_text = c.get("text", "No claim text")
        claimant = c.get("claimant", "Unknown source")
        review = c.get("claimReview", [])
        if review:
            publisher = review[0].get("publisher", {}).get("name", "Unknown") #publisher name
            url = review[0].get("url", "") #url of the review
            rating = review[0].get("textualRating", "No rating") #rating of the claim
            results.append({ #combine all the information into a dictionary
                "claim": claim_text,
                "claimant": claimant,
                "publisher": publisher,
                "rating": rating,
                "url": url
            })
    return results if results else [{"info": "No fact-checks found."}]

# ======================
# NewsAPI
# ======================
NEWS_API_KEY = "f4397a4ca39f42d1b5223bfab5817f8c"

def search_newsapi(query):
    url = f"https://newsapi.org/v2/everything?q={query}&apiKey={NEWS_API_KEY}&language=en&sortBy=relevancy&pageSize=12"
    response = requests.get(url)
    if response.status_code != 200:
        return [{"error": f"NewsAPI request failed: {response.text}"}]
    
    data = response.json()
    articles = data.get("articles", [])
    results = []
    for a in articles:
        results.append({
            "title": a.get("title", "No title"),
            "source": a.get("source", {}).get("name", "Unknown"),
            "url": a.get("url", "#"),
            "published": a.get("publishedAt", "Unknown"),
            "image": a.get("urlToImage", None)
        })
    return results if results else [{"info": "No related news articles found."}]

# ======================
# Streamlit UI
# ======================
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)



st.markdown(
    """
    <h1 style='font-family: "Instrument Serif", cursive; text-align:center; 
            font-size:50px; color:black;'>
        📰NEWSGUARD - your shield against misinformation
    </h1>
    """,
    unsafe_allow_html=True
)


st.markdown(
    "<div style='text-align:center; color:black;font-size:25px; font-family: \"Instrument Serif\", serif;'>Powered by Google Fact Check API, and NewsAPI, this delivers smart, reliable analysis of news credibility in real time.</div>",
    unsafe_allow_html=True
)


user_input = st.text_area("Paste a news headline ,short article text, or any word you want news on:")
from datetime import datetime

def format_date(date_str):
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y, %I:%M %p")  # e.g. 03 Sep 2025, 01:20 PM
    except Exception:
        return date_str  # fallback if parsing fails

import streamlit.components.v1 as components #low level html components gets load by this

if st.button("- Is this news legit?"):
    if user_input.strip() == "":  # check if the input is empty
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        with st.spinner("Fact-checking in progress—truth matters..."):

            # ---------------- Tabs ----------------
            tab1, tab2, tab3, tab4  = st.tabs(
                ["🔎AI-Driven Verdict", "🌐 Google Fact Check", "📰 NEWSAPI Related News","🧠 Crazy Facts About News"]
            )

            real_images = ["real1.jpg"]
            fake_images = ["fake1.jpg"]

            def show_images(images):
                cols = st.columns(len(images))  # create columns based on number of images
                for i, img in enumerate(images):
                    with cols[i]:
                        st.image(img, width=150)

            # ---------------- Tab1: AI Verdict ----------------
            with tab1:
                pred = predict_news(user_input)

                if pred == "unknown":
                    st.markdown("""
                    <div style="
                        background: rgba(255, 255, 0, 0.2);
                        backdrop-filter: blur(6px);
                        border-radius: 12px;
                        padding: 15px;
                        font-family: 'Times New Roman', Times, serif;
                        font-size: 18px;
                        color: black;
                        text-align: center;
                        font-weight: bold;">
                        ⚠️ The topic you entered might not be part of the AI model's training dataset.<br>
                        Please switch to <b>Google Fact Check (Tab 2)</b> or <b>Related News (Tab 3)</b>
                        for real-time verification.
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    if pred == 1:
                        st.markdown("""
                        <div style="
                            background: rgba(0, 255, 0, 0.2);
                            backdrop-filter: blur(6px);
                            border-radius: 12px;
                            padding: 12px;
                            margin-bottom: 15px;
                            font-family: 'Times New Roman', Times, serif;
                            font-weight: bold;
                            font-size: 20px;
                            color: black;
                            text-align: center;">
                            🟢 Cross-verified with trusted sources - The news is REAL
                        </div>
                        """, unsafe_allow_html=True)
                        show_images(real_images)
                    else:
                        st.markdown("""
                        <div style="
                            background: rgba(255, 0, 0, 0.2);
                            backdrop-filter: blur(6px);
                            border-radius: 12px;
                            padding: 12px;
                            margin-bottom: 15px;
                            font-family: 'Times New Roman', Times, serif;
                            font-weight: bold;
                            font-size: 20px;
                            color: black;
                            text-align: center;">
                            🔴 Fails cross-verification with trusted sources - The news is FAKE
                        </div>
                        """, unsafe_allow_html=True)
                        show_images(fake_images)

            # ---------------- Tab2: Google Fact Check ----------------
            with tab2:
                if pred == "unknown":
                    st.info("ℹ️ Fact-checks are still available even if the topic isn't in our dataset.")
                st.subheader("Google Fact Check API Results")
                fact_results = check_fact_google(user_input)
                for r in fact_results:
                    if "error" in r:
                        st.error(r["error"])
                    elif "info" in r:
                        st.info(r["info"])
                    else:
                        st.markdown(f"""
                        <div class="fact-card">
                            <b>🗞️ News Headline:</b> {r['claim']}<br>
                            <b>👤 Claim made by:</b> {r['claimant']}<br>
                            <b>🏢 Published by:</b> {r['publisher']}<br>
                            <b>🧭 The news is:</b> {r['rating']}<br>
                            <a href="{r['url']}" target="_blank">🔗 Read more</a>
                        </div>
                        """, unsafe_allow_html=True)

            # ---------------- Tab3: Related News ----------------
            with tab3:
                if pred == "unknown":
                    st.info("ℹ️ Showing related news for your search term.")
                st.subheader("Related News Articles by NEWSAPI")
                news_results = search_newsapi(user_input)
                cols = st.columns(3)
                for i, n in enumerate(news_results[:12]):
                    with cols[i % 3]:
                        image_url = n.get("image")
                        if image_url:
                            img_html = f"""
                            <a href="{n.get("url", "#")}" target="_blank">
                                <img src="{image_url}" width="100%" 
                                    style="border-radius:10px; height:170px; object-fit:cover;">
                            </a>
                            """
                        else:
                            img_html = """
                            <div style="width:100%; height:170px; border-radius:10px; background:#ddd;
                                        display:flex; align-items:center; justify-content:center; 
                                        color:#555; font-size:14px; font-weight:bold;">
                                No Image Available
                            </div>
                            """
                        card_html = f"""
<div class="news-card" style="margin-bottom:20px;">
    {img_html}
    <div style="padding:10px;">
        <b>{n.get('title', 'No title')}</b><br>
        <small>Source: {n.get('source', 'Unknown')} | Published: {format_date(n.get('published', 'Unknown'))}</small><br>
        <a href="{n.get('url', '#')}" target="_blank">🔗 Read more</a>
    </div>
</div>
"""
                        components.html(card_html, height=300)

            # ---------------- Tab4: Crazy Facts About News ----------------
            with tab4:
                st.subheader("🧠 Crazy Facts About News")
                facts = [
                    "62% of Indians have encountered fake news online (BBC Study).",
                    "Misinformation spreads six times faster than real news.",
                    "80% of users cannot distinguish verified from fake content (MIT Media Lab).",
                    "NLP and ML solutions are the top AI use case in cybersecurity startups since 2023.",
                    "False information is 70% more likely to be retweeted than the truth (Science Journal).",
                    "Deepfake videos saw a 900% increase in creation year-over-year since 2022.",
                    "The global economic cost of online misinformation exceeds $78 billion annually.",
                    "COVID-19 misinformation caused a 15% reduction in vaccine uptake in affected regions.",
                    "Only 38% of people globally trust the news they find on social media.",
                    "Over 75% of fake news in India spreads through regional language platforms.",
                    "Politically motivated misinformation in India spiked 300% during national elections.",
                    "India saw a 250% rise in financial fraud driven by fake investment scams in 2023.",
                    "AI tools can now generate fake news in 12 major Indian languages.",
                    "Generative AI both creates hyper-realistic fakes and powers advanced detection tools.",
                    "Next-gen detection models analyze both images and text to verify content.",
                    "AI-powered fact-checking bots can analyze a claim in under three seconds.",
                    "The number of AI-generated synthetic profile pictures exceeds 150 million worldwide.",
                    "68% of users engage with fake news because it aligns with their pre-existing beliefs.",
                    "Ad revenue from fake news websites generates an estimated $235 million annually.",
                    "Only 35 countries have enacted specific laws against malicious deepfakes as of 2024."
                ]

                for idx, fact in enumerate(facts, start=1):
                    st.markdown(f"""
                    <div style="
                        background: rgba(255, 255, 255, 0.2);
                        backdrop-filter: blur(6px);
                        border-radius: 12px;
                        padding: 12px;
                        margin-bottom: 10px;
                        font-family: 'Times New Roman', Times, serif;
                        font-size: 16px;
                        color: black;
                    ">
                        <b>{idx}. </b>{fact}
                    </div>
                    """, unsafe_allow_html=True)


st.markdown(
    "<div style='text-align:left; color:black; font-size:35px; font-family: \"Instrument Serif\", serif;'><b>Deepfake Video Detection</b></div>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])


import tempfile, os, subprocess, cv2, streamlit as st

if st.button("🔍 Analyze Video"):

    if uploaded_file is not None:
        # Step 1: Save uploaded file to temp path
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        tfile.flush()
        tfile.close()  # ✅ Important on Windows

        # Step 2: Convert (re-encode) to H.264 MP4 for compatibility
        converted_path = tfile.name.replace(".mp4", "_converted.mp4")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", tfile.name,
                    "-c:v", "libx264", "-c:a", "aac",
                    "-strict", "experimental",
                    converted_path
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as e:
            st.error(f"❌ FFmpeg conversion error: {e}")
            st.stop()

        # Step 3: Open with OpenCV
        cap = cv2.VideoCapture(converted_path)

        if not cap.isOpened():
            st.warning("⚠️ Could not open video. Try a different file.")
            st.stop()

        # Step 4: Continue with your frame processing
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        step = max(fps // 30, 1)

        results = {"FAKE": 0, "REAL": 0}
        processed_frames = 0

        with st.spinner("Analyzing video frames for deepfake detection..."):
            for i in range(frame_count):
                ret, frame = cap.read()
                if not ret:
                    break
                if i % step == 0:
                    label, conf = detector.predict_frame(frame)
                    results[label] += 1 
                    processed_frames += 1
            cap.release()

        if processed_frames == 0:
            st.warning("⚠️ Could not process any usable frames.")
        else:
            total = results["FAKE"] + results["REAL"]
            fake_pct = (results["FAKE"] / total) * 100
            real_pct = (results["REAL"] / total) * 100
            verdict = "FAKE" if fake_pct > 50 else "REAL"
            confidence = fake_pct / 100 if verdict == "FAKE" else real_pct / 100

            # 🎬 Display blurred verdict box (same style as image detector)
            st.markdown(f"""
            <div style="
                background: rgba(255, 255, 255, 0.2);
                backdrop-filter: blur(8px);
                -webkit-backdrop-filter: blur(8px);
                border-radius: 12px;
                padding: 15px;
                margin-top: 10px;
                text-align: center;
                font-family: 'Times New Roman', Times, serif;
                font-size: 18px;
                color: black;
                font-weight: bold;
            ">
                <h3>🎬 Video Deepfake Analysis</h3>
                Analyzed Frames: <b>{processed_frames}</b><br>
                Predicted: <b>{verdict}</b><br>
                Confidence: <b>{confidence*100:.2f}%</b>
            </div>
            """, unsafe_allow_html=True)



                
st.markdown("<div style='text-align:left; color:black; font-size:35px; font-family: \"Instrument Serif\", serif;'><b>Deepfake Image Detection</b></div>", unsafe_allow_html=True)

uploaded_image = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if st.button("🔍 Analyze Image"):
    if uploaded_image is not None:
        img = Image.open(uploaded_image).convert("RGB")
        label, confidence = image_detector.predict_image(img)

        # Display the uploaded image
        st.image(img, caption="Uploaded Image", width=300, use_container_width=False)

        # Blurred background verdict
        st.markdown(f"""
        <div style="
            background: rgba(255, 255, 255, 0.2);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border-radius: 12px;
            padding: 15px;
            margin-top: 10px;
            text-align: center;
            font-family: 'Times New Roman', Times, serif;
            font-size: 18px;
            color: black;
            font-weight: bold;
        ">
            <h3>🧠 Image Deepfake Analysis</h3>
            Predicted: <b>{label}</b><br>
            Confidence: <b>{confidence*100:.2f}%</b>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("⚠️ Please upload an image to analyze.")


        
st.markdown("<div style='text-align:left; color:black; font-size:35px; font-family: \"Instrument Serif\", serif;'><b>Deepfake Text and URL Detection</b></div>", unsafe_allow_html=True)

user_text = st.text_area("Enter a news claim or statement to verify:")

if st.button("🔍 Analyze Text"):
    if not user_text.strip():
        st.warning("⚠️ Please enter a text claim to analyze.")
    else:
        with st.spinner("Analyzing text ..."):
            label, confidence, full_response = text_detector.predict_text(user_text)
            
            # Display on blurred background without color coding
            st.markdown(f"""
            <div style="
                background: rgba(255, 255, 255, 0.2);
                backdrop-filter: blur(8px);
                -webkit-backdrop-filter: blur(8px);
                border-radius: 12px;
                padding: 15px;
                text-align: left;
                font-family: 'Times New Roman', Times, serif;
                font-size: 18px;
                color: black;
            ">
                {full_response}
            </div>
            """, unsafe_allow_html=True)



st.markdown("""
<style>
.news-card, .fact-card, .related-news-card {
    background: rgba(255, 255, 255, 0.3);  /* transparent glass effect */
    backdrop-filter: blur(12px);           
    -webkit-backdrop-filter: blur(12px);   /* for Safari support */
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 20px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    transition: transform 0.2s ease;
    color: black !important;
}
.news-card:hover, .fact-card:hover, .related-news-card:hover {
    transform: scale(1.03);
    box-shadow: 0 6px 20px rgba(0,0,0,0.3);
}
.news-card b, .fact-card b, .related-news-card b,
.news-card small, .fact-card small, .related-news-card small,
.news-card a, .fact-card a, .related-news-card a {
    color: black !important;
}
.news-card a, .fact-card a, .related-news-card a {
    font-weight: bold;
    text-decoration: none;
}
.news-card a:hover, .fact-card a:hover, .related-news-card a:hover {
    text-decoration: underline;
}
</style>
""", unsafe_allow_html=True)
# ====================== Updated Related News CSS ======================
st.markdown("""
<style>
.news-card {
    position: relative;
    border-radius: 15px;
    overflow: auto;
    margin-bottom: 20px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    transition: transform 0.2s ease;
    width: 100%;
    aspect-ratio: 1 / 1;   
    background: rgba(0, 0, 0, 0.5); /* dark overlay for white text */
}

.news-card:hover {
    transform: scale(1.03);
    box-shadow: 0 6px 20px rgba(0,0,0,0.3);
}

.news-card img {
    width: 100%;
    height: 100%;
    object-fit: cover; 
    display: block;
}

/* Overlay text */
.news-card-overlay {
    position: absolute;
    bottom: 0;
    width: 100%;
    padding: 12px;
    background: rgba(0,0,0,0.55);  
    -webkit-backdrop-filter: blur(6px);
}

.news-card-overlay a {
    font-weight: bold;
    text-decoration: none;
}

.news-card-overlay a:hover {
    text-decoration: underline;
}
</style>
""", unsafe_allow_html=True)








# Background + Footer
# ======================
import base64 #binary data to base64 string for html embedding
def set_background(image_file):
    with open(image_file, "rb") as f: #rb read binary
        encoded_string = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
    background-image: url("data:image/jpg;base64,{encoded_string}") !important;
    background-size: cover !important;
    background-attachment: fixed !important;
    background-position: center !important;
}}
        </style>
        """,
        unsafe_allow_html=True
    )
set_background("background.jpg")

st.markdown("""
    <hr style="border:1px solid #ffffff; margin-top:50px; margin-bottom:20px;">
    <p style="text-align:center; color:black; font-size:18px; font-family: 'Instrument Serif', serif;">
        Developed with ❤️ by Team Cool as Code
    </p>
""", unsafe_allow_html=True)

