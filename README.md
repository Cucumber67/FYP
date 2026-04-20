# Vision-Based Collision Detection Warning

**Author:** Jian Thong  
**Domain:** Deep Learning, Advanced Driver Assistance Systems (ADAS), Edge AI  

## 📌 Project Overview
This project is an intelligent, real-time Forward Collision Warning (FCW) system and automated dashboard camera logger. It processes raw dashcam footage to predict imminent collisions and intelligently logs forensic evidence (including License Plates) to the cloud during high-risk anomalies. 

### **Core Architecture**
1. **Spatial Vision (Ensemble):** YOLOv8n (Local Features) + RT-DETR-l (Global Context) fused via NMS (IoU=0.35).
2. **Kinematic Physics:** Calculates Time-to-Collision (TTC) using a 15-Frame Rolling Median Filter.
3. **Hazard Logic:** XGBoost classifier dynamically predicts Safe/Danger states.
4. **Forensic Extraction:** Dynamic Spatial Cropping isolates vehicle plates for lightweight PaddleOCR alphanumeric extraction.
5. **Intelligent Logging:** Firebase cloud integration for event-triggered pre-crash video and data storage.

---

## ⚙️ System Requirements
To run this system locally, the host machine must meet the following specifications:
* **OS:** Windows 10/11 or Ubuntu 20.04+
* **GPU:** Dedicated NVIDIA GPU.
* **Software:** Python 3.9 - 3.11 installed.

---

## 🚀 Installation Guide

### Step 1: Clone the Repository
Open your terminal or command prompt and clone this project:
```bash
git clone https://github.com/Cucumber67/FYP
cd FYP/FYP_Web_Demo

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt


# To run the system
python app.py
