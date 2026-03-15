# 📷 **Real-Time Face Detection System**
### Developed by: Tonia M. Ethuakhor | 📅 Date: March 2026

## 📝 **Executive Summary**
This project delivers a high-performance web application for real-time face detection. By leveraging Python, OpenCV, and Streamlit, the system implements the Viola-Jones framework to identify human faces within a live video stream. The primary conclusion of this work is that classical computer vision techniques remain highly effective for low-latency tasks on standard hardware without requiring specialised GPU hardware.

## 🎯 **Project Overview & Objective**
The objective is to create an interactive dashboard that allows users to observe and manipulate face detection parameters. The system aims to provide a stable, responsive interface where detection accuracy can be fine-tuned to suit different lighting conditions and environments.

## 💡 **Rationale & Model Selection**
The Haar Cascade method was selected for this project due to its historical reliability and computational efficiency. While deep learning models offer high accuracy, they often require significant processing power. The Viola-Jones algorithm provides a superior balance for real-time applications, ensuring the video stream remains smooth on standard consumer laptops.

## 🛠️ **Tools & Frameworks**
*   **Language:** Python 3.x
*   **Computer Vision:** OpenCV (Open Source Computer Vision Library)
*   **Web Interface:** Streamlit
*   **Image Processing:** Pillow (PIL)

## 🏆 **Key Technical Achievements**
*   **Real-Time Parameter Tuning:** Successfully integrated dynamic sliders to adjust the Scale Factor and Minimum Neighbours mid-stream.
*   **Detection Stability:** Achieved a consistent Bounding Box presence by optimising the internal scanning logic.
*   **Data Export:** Developed a reliable image-saving feature with unique timestamps to prevent file overwriting.

## 📊 **How Success is Measured**
Success is defined by three key metrics:
1.  **Latency:** Maintaining a high frame rate during live detection.
2.  **Accuracy:** Correctly identifying the primary subject's face.
3.  **Reliability:** Minimising **'Ghost' Detections** (False Positives) in complex environments.

## 🧩 **Technical Challenges**
The primary challenge involved Background Noise from patterned clothing and cluttered environments, which caused flickering boxes. This was resolved by implementing a `minSize` constraint and increasing the Minimum Neighbours threshold to ensure the system only identifies high-confidence facial structures.

## 📖 **Glossary**
*   **Viola-Jones Algorithm:** The mathematical 'engine' used to find faces in a video instantly.
*   **Haar Cascade (face_cascade):** A digital 'blueprint' of a human face used as a reference to recognise features.
*   **CascadeClassifier:** The programming tool used to load the model and apply it to the video.
*   **Scale Factor:** A setting determining how much to 'zoom' while searching for faces of different sizes.
*   **Bounding Box:** The visual rectangle drawn around a face to highlight its location.
*   **Minimum Neighbours (neighbors_val):** A 'certainty' setting used to provide a stable, consistent result.
*   **'Ghost' Detections (False Positives):** Visual errors where the system incorrectly identifies a face where none exists.
*   **Grayscale:** A black-and-white version of the video used to focus on shapes rather than colour.
*   **Convert BGR to RGB (COLOR_BGR2RGB):** A colour 'translation' ensuring skin tones look natural in web browsers.

## 📂 **Data Source & Model Attribution**
The system utilises the `haarcascade_frontalface_default.xml` dataset, which is a pre-trained model for frontal face detection.

*   **Source:** [Official OpenCV GitHub Repository](https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml)
*   **Content:** This dataset contains a collection of features (mathematical patterns of light and dark) that represent the structural characteristics of a human face.
*   **Function:** The model enables the CascadeClassifier to distinguish between facial structures and Background Noise within a video stream.


## 🚀 **Summary & Next Steps**
In summary, this project demonstrates a functional, user-friendly implementation of traditional computer vision. Future enhancements will include:
*   Integration of eye and smile detection using nested cascades.
*   Implementation of a 'Face Counter' to track multiple subjects in a single frame.
