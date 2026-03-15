# Real-Time Face Detection System (Viola-Jones Framework)
# Developed by: Tonia M. Ethuakhor | Date: March 2026

import cv2
import os
import time
import numpy as np
import streamlit as st
from PIL import Image

# 1. APPLICATION CONFIGURATION
st.set_page_config(page_title="Viola-Jones Face Detector", page_icon="📷", layout="wide")

def initialise_interface():
    """Renders the branding, documentation, and configuration tools in the sidebar."""
    
    # --- MAIN INTERFACE HEADER ---
    st.title("📷 Face Detection System")
    st.caption("👤 Developed by: Tonia M. Ethuakhor | 📅 Date: March 2026")
    
    st.markdown("""
    ### 📝 Quick Start Guide
    1. **Configure Parameters:** Adjust the detection sensitivity in the sidebar.
    2. **Initialise Stream:** Click **'Start Detection'** to activate the webcam.
    3. **Export Results:** Use **'Save Captured Image'** to download the processed frame.
    ---
    """)

    # --- SIDEBAR DOCUMENTATION & SETTINGS ---
    st.sidebar.header("📂 Project Documentation")

    with st.sidebar.expander("🎯 Overview & Rationale"):
        st.markdown("""
        **Project Goal:**  
        To develop a highly efficient, real-time face detection system demonstrating the **Viola-Jones framework**.

        **Rationale:**  
        The **Haar Cascade** method remains a standard for edge computing due to its minimal computational requirements. This allows the application to run on standard **GPU hardware** or CPUs without requiring specialised, high-powered processors.
        """)

    with st.sidebar.expander("📖 Glossary"):
        st.markdown("""
        *   **Viola-Jones Algorithm:** The mathematical 'engine' that allows the computer to find faces in a video almost instantly.
        *   **Haar Cascade:** A digital 'blueprint' of a human face used as a reference to recognise features.
        *   **CascadeClassifier (face_cascade):** The programming tool used to load the **Haar Cascade** and apply it to the video.
        *   **Scale Factor:** A setting determining how much to 'zoom' while searching for faces of different sizes.
        *   **Bounding Box:** The visual rectangle drawn around a face to highlight and 'bound' its location within the video frame.
        *   **Minimum Neighbours (neighbors_val):** A 'certainty' setting. Increasing this ensures the system is more confident, providing a stable, consistent **Bounding Box**.
        *   **'Ghost' Detections (False Positives):** Visual errors where the system incorrectly identifies a face where none exists, often caused by **Background Noise**.
        *   **Background Noise:** Visual clutter or complex patterns in the environment that can interfere with the detection process.
        *   **Grayscale:** A black-and-white version of the video used to focus on **shapes** rather than colour data.
        *   **video_stream:** The live feed coming directly from the webcam into the application.
        *   **Annotate faces:** The process of drawing a **Bounding Box** around a face once successfully identified.
        *   **Convert BGR to RGB (COLOR_BGR2RGB):** A colour 'translation' that ensures skin tones look natural in web browsers.
        *   **Exporting images (output_image):** The final step where the app takes a 'snapshot' and saves it as a file on the device.
        """)

    with st.sidebar.expander("🚀 How it Works"):
        st.markdown("""
        *   **Preprocessing:** Converts the **video_stream** to **Grayscale** for intensity analysis.
        *   **Feature Extraction:** Utilises **Haar-like features** to identify facial structures.
        *   **Cascade Classification:** Rejects non-face regions quickly through multiple stages to ensure speed.
        """)

    with st.sidebar.expander("🛠️ Technology Stack"):
        st.markdown("""
        * **Language:** Python 3.x
        * **Library:** OpenCV (Computer Vision)
        * **Framework:** Streamlit (Web UI)
        * **Model Source:** Intel Haar Cascade (Open Source)
        """)

    st.sidebar.markdown("[🔗 View Source Code on GitHub](https://github.com)")
    st.sidebar.markdown("---")
    st.sidebar.header("🛠️ Detection Parameters")
    
    scale_val = st.sidebar.slider("Scale Factor", 1.1, 2.0, 1.1, step=0.1)
    
    # Increases detection certainty to provide stable, consistent bounding boxes.
    neighbors_val = st.sidebar.slider("Minimum Neighbours", 1, 20, 8)
    
    colour_hex = st.sidebar.color_picker("🎨 Boundary Colour", "#00FFFF")
    colour_bgr = tuple(int(colour_hex.lstrip('#')[i:i+2], 16) for i in (4, 2, 0))
    
    return scale_val, neighbors_val, colour_bgr

def process_video(scale, neighbors, colour):
    """Handles the webcam stream and executes the detection logic."""
    
    # Loads the classifier from the project's root folder for portability
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    
    # Initialises the live video_stream from the webcam
    video_stream = cv2.VideoCapture(0)
    frame_placeholder = st.empty()
    
    if 'captured_frame' not in st.session_state:
        st.session_state['captured_frame'] = None

    stop_trigger = st.button("Stop Detection")

    while video_stream.isOpened() and not stop_trigger:
        success, frame = video_stream.read()
        if not success:
            st.error("The webcam stream could not be accessed. Please verify device connection.")
            break

        grayscale_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Execute detection with user-defined parameters
        detected_faces = face_cascade.detectMultiScale(
            grayscale_frame, 
            scaleFactor=scale, 
            minNeighbors=neighbors,
            minSize=(150, 150)
        )

        # Annotate faces by drawing a Bounding Box around detected regions
        for (x, y, w, h) in detected_faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)

        # Convert BGR to RGB (COLOR_BGR2RGB) for correct web browser rendering
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        st.session_state['captured_frame'] = rgb_frame
        
        # Renders the processed video frame at a fixed width to maintain a clean dashboard layout
        frame_placeholder.image(rgb_frame, channels="RGB", width=800)

    video_stream.release()

def main():
    """Main execution entry point for the application."""
    scale, neighbors, colour = initialise_interface()

    if st.button("Start Detection"):
        process_video(scale, neighbors, colour)

    # Uses timestamps to prevent file overwriting during export
    if st.session_state.get('captured_frame') is not None:
        if st.button("Save Captured Image"):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"face_capture_{timestamp}.png"
            
            # Exporting images to the local directory
            output_image = Image.fromarray(st.session_state['captured_frame'])
            output_image.save(filename)
            st.success(f"The image has been successfully exported as '{filename}'.")

if __name__ == "__main__":
    main()