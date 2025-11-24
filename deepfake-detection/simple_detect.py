import streamlit as st
import os
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '3'

import google.generativeai as genai
from PIL import Image
import cv2
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Configure Gemini
API_KEY = "AIzaSyDB7rri8L96rpQ762S6Ng32Im_UZTzE6Wk"
genai.configure(api_key=API_KEY)

st.set_page_config(page_title="Deepfake Detector", page_icon="🔍")

# Simple Header
st.title("🔍 Deepfake Detection System")
st.markdown("Upload an image to check if it's real or AI-generated")
st.markdown("---")

def advanced_cv_analysis(image):
    """Advanced Computer Vision with better thresholds"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 1. SKIN TEXTURE ANALYSIS (Most Important!)
    # Detect face region
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) > 0:
        x, y, w, h = faces[0]
        # Analyze cheek/forehead area (skin region)
        skin_region = gray[y+h//4:y+h//2, x+w//3:x+2*w//3]
        
        # Calculate texture detail
        laplacian = cv2.Laplacian(skin_region, cv2.CV_64F)
        texture_detail = np.var(laplacian)
        
        # Real photos: texture > 50 (has pores/details)
        # AI/Smooth: texture < 30
        if texture_detail > 50:
            texture_score = 10  # Real
        elif texture_detail > 30:
            texture_score = 30  # Borderline
        else:
            texture_score = 70  # Fake (too smooth)
    else:
        texture_score = 50
        texture_detail = 0
    
    # 2. EDGE SHARPNESS
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size
    
    # Real: edge_density > 0.08
    # Fake: edge_density < 0.05
    if edge_density > 0.08:
        edge_score = 10
    elif edge_density > 0.05:
        edge_score = 30
    else:
        edge_score = 60
    
    # 3. NOISE PATTERN
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    noise = np.abs(gray.astype(float) - blur.astype(float))
    noise_std = np.std(noise)
    
    # Real: noise > 3 (camera sensor noise)
    # Fake: noise < 2 (AI is too clean)
    if noise_std > 3:
        noise_score = 10
    elif noise_std > 2:
        noise_score = 30
    else:
        noise_score = 60
    
    # COMBINED CV SCORE
    cv_score = (texture_score * 0.6 + edge_score * 0.2 + noise_score * 0.2)
    
    return cv_score, {
        'texture_detail': texture_detail,
        'edge_density': edge_density,
        'noise_std': noise_std,
        'face_detected': len(faces) > 0
    }

def gemini_analysis(image_pil):
    """Gemini AI with BALANCED prompt (not too strict)"""
    if image_pil.mode != 'RGB':
        image_pil = image_pil.convert('RGB')
    
    model = genai.GenerativeModel('gemini-2.0-flash-exp')
    
    prompt = """You are an expert deepfake detector. Analyze this image carefully.

REAL PHOTO indicators:
✓ Visible skin pores and texture
✓ Natural lighting with realistic shadows
✓ Fine hair details and natural edges
✓ Natural facial asymmetry
✓ Camera noise/grain visible
✓ Professional retouching is OK (not fake)

FAKE/AI indicators:
✗ Completely smooth/waxy skin (NO pores)
✗ Plastic/synthetic appearance
✗ Perfect unnatural symmetry
✗ Blurred hair edges
✗ Background artifacts/distortions
✗ Lifeless/glassy eyes
✗ Impossibly perfect features

IMPORTANT:
- Professional photos with retouching = REAL (not fake)
- Only mark FAKE if clear AI generation signs
- SUSPICIOUS = if unsure

Format:
VERDICT: [REAL/FAKE/SUSPICIOUS]
CONFIDENCE: [0-100]%
KEY_INDICATORS: [List main signs you found]
REASONING: [Brief explanation]"""

    response = model.generate_content([prompt, image_pil])
    result = response.text
    
    # Parse result
    verdict = "SUSPICIOUS"
    confidence = 50
    
    for line in result.split('\n'):
        if 'VERDICT:' in line.upper():
            verdict = line.split(':')[1].strip()
        if 'CONFIDENCE:' in line.upper():
            try:
                confidence = int(''.join(filter(str.isdigit, line)))
            except:
                pass
    
    return verdict, confidence, result

# Upload section
uploaded_file = st.file_uploader("Choose an image", type=['png', 'jpg', 'jpeg', 'webp'])

if uploaded_file:
    # Save and load
    with open("temp.jpg", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    image_pil = Image.open(uploaded_file)
    image_cv = cv2.imread("temp.jpg")
    
    # Display image
    st.image(image_pil, width=400)
    
    # Analyze button
    if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
        
        with st.spinner("Analyzing..."):
            
            # Run both analyses
            cv_score, cv_details = advanced_cv_analysis(image_cv)
            ai_verdict, ai_conf, ai_result = gemini_analysis(image_pil)
            
            # Convert AI verdict to score
            if 'FAKE' in ai_verdict.upper():
                ai_score = 80
            elif 'SUSPICIOUS' in ai_verdict.upper():
                ai_score = 50
            elif 'REAL' in ai_verdict.upper():
                ai_score = 20
            else:
                ai_score = 50
            
            # DISPLAY RESULTS
            st.markdown("---")
            st.subheader("📊 Analysis Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Computer Vision Score", f"{cv_score:.0f}/100")
                if cv_score > 55:
                    st.error("🔴 High fake probability")
                elif cv_score > 35:
                    st.warning("🟡 Some concerns")
                else:
                    st.success("🟢 Natural features")
                
                # Show details
                if cv_details['face_detected']:
                    st.caption(f"✓ Face detected")
                    st.caption(f"Texture: {cv_details['texture_detail']:.1f}")
                    st.caption(f"Edges: {cv_details['edge_density']:.3f}")
                    st.caption(f"Noise: {cv_details['noise_std']:.2f}")
            
            with col2:
                st.metric("AI Analysis", ai_verdict)
                st.caption(f"Confidence: {ai_conf}%")
                
                if 'FAKE' in ai_verdict.upper():
                    st.error("🔴 AI detected fake")
                elif 'SUSPICIOUS' in ai_verdict.upper():
                    st.warning("🟡 AI uncertain")
                else:
                    st.success("🟢 AI says real")
            
            # FINAL VERDICT with BETTER WEIGHTING
            st.markdown("---")
            st.subheader("🎯 Final Verdict")
            
            # Give more weight to CV (more reliable)
            final_score = (cv_score * 0.60) + (ai_score * 0.40)
            
            # Progress bar
            st.progress(final_score / 100)
            st.markdown(f"### Combined Score: **{final_score:.1f}/100**")
            
            # BETTER THRESHOLDS
            if final_score > 55:
                st.error("# 🚫 LIKELY FAKE")
                st.warning("Multiple indicators suggest AI generation")
            elif final_score > 35:
                st.warning("# ⚠️ SUSPICIOUS")
                st.info("Some concerning characteristics detected")
            else:
                st.success("# ✅ LIKELY REAL")
                st.info("Image appears authentic")
            
            # What was detected
            st.markdown("**Key Findings:**")
            
            issues = []
            if cv_details['texture_detail'] < 30:
                issues.append("• Overly smooth skin texture")
            if cv_details['edge_density'] < 0.05:
                issues.append("• Blurred/soft edges")
            if cv_details['noise_std'] < 2:
                issues.append("• Missing natural noise")
            
            if issues:
                st.markdown("\n".join(issues))
            else:
                st.markdown("• Natural texture and details present")
                st.markdown("• Realistic edge definition")
                st.markdown("• Camera noise patterns detected")
            
            # Full details
            with st.expander("🔬 Technical Details"):
                st.markdown("**Computer Vision Metrics:**")
                st.write(f"- Texture Detail: {cv_details['texture_detail']:.2f} (Real > 50)")
                st.write(f"- Edge Density: {cv_details['edge_density']:.4f} (Real > 0.08)")
                st.write(f"- Noise Level: {cv_details['noise_std']:.2f} (Real > 3)")
                
                st.markdown("**AI Analysis:**")
                st.text(ai_result)
            
            # Cleanup
            os.remove("temp.jpg")

# Footer
st.markdown("---")
st.caption("🔍 Simple & Accurate: CV Analysis + Gemini AI (No TensorFlow)")
