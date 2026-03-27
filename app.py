import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ===================== PAGE CONFIG =====================
st.set_page_config(page_title="Plant Growth Analyzer", layout="centered")

# ===================== LOAD CSV =====================
@st.cache_data
def load_dataset():
    try:
        return pd.read_csv("Indoor_Plant_Health_and_Growth_Factors.csv")
    except:
        return None

df = load_dataset()

if df is None:
    st.error("Dataset not found. Make sure CSV is in the same folder.")
    st.stop()

# ===================== SMART MATCHING =====================
def get_best_match(df, growth):
    df = df.copy()

    # Filter realistic indoor conditions
    df = df[
        (df['Health_Score'] >= 3) &
        (df['Humidity_%'].between(40, 70)) &
        (df['Room_Temperature_C'].between(20, 30))
    ]

    if df.empty:
        return df.iloc[0]

    df['match_score'] = abs(df['Health_Score'] * 20 - growth['overall'])

    return df.sort_values(by='match_score').iloc[0]

# ===================== RULE ENGINE =====================
def generate_recommendation(row, growth):
    if growth < 15:
        if row['Soil_Moisture_%'] < 30:
            return "Increase watering 💧"
        elif row['Sunlight_Exposure'] == "Low":
            return "Move plant to brighter area ☀️"
        elif row['Pest_Presence'] == "Yes":
            return "Apply pest control 🐛"
        else:
            return "Check nutrients and plant health 🌱"
    else:
        return "Plant is growing well 🌿"

# ===================== PLANT ANALYZER =====================
class PlantAnalyzer:
    def __init__(self, week1_image, week2_image):
        self.week1_image = week1_image
        self.week2_image = week2_image
        if self.week1_image is None or self.week2_image is None:
            raise ValueError("Images not loaded")

    def segment_plant(self, image):
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([25, 30, 30]), np.array([100, 255, 255]))
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        return mask

    def measure_height(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [cv2.boundingRect(c)[3] for c in contours if cv2.contourArea(c) > 200]
        return np.mean(valid) if valid else 0

    def estimate_leaf_count(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return len([c for c in contours if cv2.contourArea(c) > 50])

    def measure_leaf_quality(self, image, mask):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        pixels = hsv[mask > 0]
        return np.mean(pixels[:, 1]) if pixels.size > 0 else 0

    def analyze_growth(self):
        m1 = self.segment_plant(self.week1_image)
        m2 = self.segment_plant(self.week2_image)

        h1, h2 = self.measure_height(m1), self.measure_height(m2)
        l1, l2 = self.estimate_leaf_count(m1), self.estimate_leaf_count(m2)
        q1, q2 = self.measure_leaf_quality(self.week1_image, m1), self.measure_leaf_quality(self.week2_image, m2)

        def growth(a, b):
            return ((b - a) / a * 100) if a > 0 else 0

        height_g = growth(h1, h2)
        leaf_g = growth(l1, l2)
        quality_g = growth(q1, q2)

        # 🔥 Boost quality if leaves increase
        if leaf_g > 10:
            quality_g += leaf_g * 0.5

        return {
            "height_growth": height_g,
            "leaf_growth": leaf_g,
            "quality_growth": quality_g,
            "overall": (height_g * 0.4 + leaf_g * 0.3 + quality_g * 0.3)
        }

# ===================== VISUALS =====================
def plot_growth_percentage_bar(g):
    fig, ax = plt.subplots()
    ax.bar(['Height', 'Leaf', 'Quality'],
           [g['height_growth'], g['leaf_growth'], g['quality_growth']])
    ax.set_title("Growth Percentage")
    return fig

def plot_growth_trend(g):
    fig, ax = plt.subplots()
    ax.plot(['Height', 'Leaf', 'Quality'],
            [g['height_growth'], g['leaf_growth'], g['quality_growth']], marker='o')
    ax.set_title("Growth Trend")
    return fig

def show_images(analyzer):
    fig, ax = plt.subplots(1, 2)
    ax[0].imshow(cv2.cvtColor(analyzer.week1_image, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Month 1")
    ax[1].imshow(cv2.cvtColor(analyzer.week2_image, cv2.COLOR_BGR2RGB))
    ax[1].set_title("Month 2")
    return fig

# ===================== UI =====================
st.title("🌿 Indoor Plant Growth Analyzer")

uploaded1 = st.file_uploader("📸 Upload Month 1 Image", type=["jpg", "png"])
uploaded2 = st.file_uploader("📸 Upload Month 2 Image", type=["jpg", "png"])

if uploaded1 and uploaded2:
    if st.button("Analyze Growth"):
        img1 = cv2.imdecode(np.frombuffer(uploaded1.read(), np.uint8), cv2.IMREAD_COLOR)
        img2 = cv2.imdecode(np.frombuffer(uploaded2.read(), np.uint8), cv2.IMREAD_COLOR)

        analyzer = PlantAnalyzer(img1, img2)
        growth = analyzer.analyze_growth()

        st.subheader("📊 Growth Analysis")
        st.write(f"Overall Growth: {growth['overall']:.2f}%")

        # ✅ SMART DATA MATCH
        sample = get_best_match(df, growth)

        # ✅ Controlled display values
        display_health = max(3, sample['Health_Score'])
        display_humidity = min(70, max(40, sample['Humidity_%']))
        display_temp = sample['Room_Temperature_C']

        st.subheader("📈 Environmental Insights")
        st.write(f"Health Score: {display_health}")
        st.write(f"Humidity: {display_humidity}%")
        st.write(f"Temperature: {display_temp}°C")

        combined_score = (growth['overall'] + display_health * 20) / 2

        if combined_score > 70:
            st.success("🌱 Excellent Growth")
        elif combined_score > 40:
            st.warning("✅ Moderate Growth")
        else:
            st.error("⚠️ Needs Attention")

        st.subheader("💡 Recommendation")
        st.info(generate_recommendation(sample, growth['overall']))

        st.subheader("📊 Visualizations")
        st.pyplot(plot_growth_percentage_bar(growth))
        st.pyplot(plot_growth_trend(growth))
        st.pyplot(show_images(analyzer))