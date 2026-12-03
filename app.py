
import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
from utils.model import ChestXRayClassifier
import os

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="ChestX AI | Medical Intelligence",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ----------------------------
# Custom CSS - UI Only
# ----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #F1F5F9;
}

header {visibility: hidden;}

.block-container {
    padding: 2rem 4rem 3rem 4rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #172554, #102C46, #0F766E);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #254766;
    margin-bottom: 30px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #CBD5E1;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #F8FAFC;
    margin: 20px 0 15px 0;
}

.info-card {
    background: #131E31;
    border: 1px solid #26364C;
    padding: 20px;
    border-radius: 14px;
    min-height: 110px;
}

.info-label {
    color: #94A3B8;
    font-size: 13px;
    margin-bottom: 8px;
}

.info-value {
    color: #F8FAFC;
    font-size: 20px;
    font-weight: 700;
}

.result-card {
    background: #132A35;
    border: 1px solid #0E7490;
    padding: 22px;
    border-radius: 15px;
    margin-top: 15px;
}

.result-title {
    color: #67E8F9;
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
}

.result-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

div[data-testid="stFileUploader"] {
    background: #131E31;
    border: 1px dashed #0E7490;
    border-radius: 15px;
    padding: 20px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

.stButton > button {
    background: linear-gradient(90deg, #0891B2, #0D9488);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 600;
    transition: 0.2s;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0E7490, #0F766E);
    border: none;
    color: white;
    transform: translateY(-2px);
}

div[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #334155;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 30px 0 5px 0;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

@media(max-width: 768px) {
    .block-container {
        padding: 1rem;
    }
    .hero h1 {
        font-size: 27px;
    }
}
</style>
""", unsafe_allow_html=True)


# ----------------------------
# Load Model - Original Logic
# ----------------------------
@st.cache_resource
def load_model():
    input_shape = 3
    output_shape = 3
    hidden_units = 10

    model = ChestXRayClassifier(input_shape, output_shape, hidden_units)
    state_dict = torch.load(
        "model_3.pth",
        map_location=torch.device("cpu")
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


model = load_model()


# ----------------------------
# Original Transforms
# ----------------------------
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ----------------------------
# Original Class Labels
# ----------------------------
CLASS_NAMES = ["Normal", "Pneumonia", "COVID-19"]


# ----------------------------
# Original Prediction Function
# ----------------------------
def predict(image: Image.Image):
    image = data_transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return CLASS_NAMES[predicted.item()]


# ----------------------------
# Original Feedback Function
# ----------------------------
def save_wrong_feedback(image, filename, predicted_label):
    feedback_dir = "feedback"
    os.makedirs(feedback_dir, exist_ok=True)

    save_path = os.path.join(
        feedback_dir,
        f"WRONG_{predicted_label}_{filename}"
    )
    image.save(save_path)


# ----------------------------
# Dashboard Header
# ----------------------------
st.markdown("""
<div class="hero">
    <div style="font-size:14px;color:#67E8F9;font-weight:700;">
        ✦ AI-POWERED MEDICAL IMAGING
    </div>
    <h1>ChestX AI Dashboard</h1>
    <p>
        Intelligent chest X-ray image classification.
        Analyze images across three diagnostic categories.
    </p>
</div>
""", unsafe_allow_html=True)


# ----------------------------
# Dashboard Information
# ----------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">AI MODEL</div>
        <div class="info-value">PyTorch CNN</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">SUPPORTED CLASSES</div>
        <div class="info-value">03 Categories</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">INPUT RESOLUTION</div>
        <div class="info-value">224 × 224</div>
    </div>
    """, unsafe_allow_html=True)


# ----------------------------
# Upload Section
# ----------------------------
st.markdown(
    '<div class="section-title">📤 Upload Chest X-Ray Images</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload one or multiple X-ray images to begin the AI analysis."
)

uploaded_files = st.file_uploader(
    "Choose X-ray images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help="Supported formats: JPG, JPEG and PNG"
)


# ----------------------------
# Prediction Section
# ----------------------------
if uploaded_files:

    st.markdown(
        '<div class="section-title">🔬 Image Analysis Workspace</div>',
        unsafe_allow_html=True
    )

    st.caption(f"{len(uploaded_files)} image(s) uploaded successfully.")

    for index, uploaded_file in enumerate(uploaded_files):

        image = Image.open(uploaded_file).convert("RGB")

        with st.container(border=True):

            left, right = st.columns([1, 1.2], gap="large")

            with left:
                st.markdown("**X-Ray Preview**")
                st.image(
                    image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

            with right:
                st.markdown("**Analysis Panel**")

                st.markdown(
                    f"<div class='info-card'>"
                    f"<div class='info-label'>FILE NAME</div>"
                    f"<div class='info-value' style='font-size:15px;'>"
                    f"{uploaded_file.name}</div></div>",
                    unsafe_allow_html=True
                )

                st.write("")

                predict_key = f"predict_{index}"

                if st.button(
                    "🔍 Run AI Analysis",
                    key=predict_key,
                    use_container_width=True
                ):
                    prediction = predict(image)

                    st.session_state[
                        f"prediction_{index}"
                    ] = prediction

                    st.session_state[
                        f"image_{index}"
                    ] = image.copy()

                    st.session_state[
                        f"filename_{index}"
                    ] = uploaded_file.name

                prediction = st.session_state.get(
                    f"prediction_{index}"
                )

                if prediction:

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-title">
                                AI CLASSIFICATION RESULT
                            </div>
                            <div class="result-value">
                                {prediction}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.write("")

                    feedback_key = f"feedback_{index}"

                    if st.button(
                        "❌ Report Incorrect Prediction",
                        key=feedback_key
                    ):
                        save_wrong_feedback(
                            st.session_state[f"image_{index}"],
                            st.session_state[f"filename_{index}"],
                            prediction
                        )

                        st.success(
                            "Feedback recorded successfully!"
                        )


# ----------------------------
# Medical Disclaimer
# ----------------------------
st.markdown("---")

st.warning(
    "⚕️ **Medical Disclaimer:** This application is an educational "
    "AI/ML project and is not a substitute for professional medical "
    "diagnosis. Predictions may be incorrect. Always consult a "
    "qualified healthcare professional."
)


# ----------------------------
# Footer
# ----------------------------
st.markdown("""
<div class="footer">
    CHESTX AI • POWERED BY PYTORCH
    <br><br>
    AI-Assisted Medical Image Classification
</div>
""", unsafe_allow_html=True)
