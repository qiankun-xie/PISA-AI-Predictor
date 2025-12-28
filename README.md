# 🧪 PISA-AI: Machine Learning for RAFT-PISA Morphology Prediction

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-v2.2%20(Industrial%20Pilot)-orange.svg)]()
[![Lab](https://img.shields.io/badge/Lab-An%20Zesheng%20Group-red.svg)](http://www.jlu.edu.cn)

> **A data-driven platform to predict morphologies (Sphere, Worm, Vesicle) in Polymerization-Induced Self-Assembly (PISA) via XGBoost and Bayesian Optimization.**

---

## 📖 Overview (项目简介)

**PISA-AI** is an industrial-grade machine learning pipeline developed by **An Zesheng Research Group** at Jilin University. It addresses the challenge of constructing phase diagrams in RAFT-PISA, which traditionally requires labor-intensive trial-and-error experiments.

By integrating **Chemoinformatics (RDKit)** with **Machine Learning (XGBoost)**, this tool allows researchers to:
1.  **Predict** self-assembled morphologies from chemical structures and reaction conditions.
2.  **Inverse Design** experimental parameters (DP, Solid Content) for a target morphology (e.g., pure Vesicle).
3.  **Visualize** high-resolution phase diagrams automatically.

---

## ✨ Key Features (核心功能)

* **🧪 Multi-Dimensional Featurization**: Combines explicit process parameters (DP, solid content, solvent $\epsilon$) with deep molecular representations (1024-bit Morgan Fingerprints + LogP/TPSA).
* **🧠 High-Performance Brain**: Built on **XGBoost**, optimized for tabular chemical data with imbalanced classes.
* **🎯 Inverse Design**: Utilizes **Bayesian Optimization (Gaussian Processes)** to recommend optimal synthesis conditions with confidence scores.
* **📊 Interactive Dashboard**: A user-friendly Web UI based on **Streamlit**—no coding required for end-users.
* **🛡️ Solvent-Aware**: Capable of distinguishing solvent effects (e.g., Water vs. Ethanol) via physicochemical parameterization.

---

## ⚙️ Installation (安装指南)

### Prerequisites
* Python 3.9 or higher
* Conda (Recommended)

### Quick Start
1.  **Clone the repository**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/PISA-AI-Predictor.git](https://github.com/YOUR_USERNAME/PISA-AI-Predictor.git)
    cd PISA-AI-Predictor
    ```

2.  **Create a virtual environment**
    ```bash
    conda create -n pisa_ai python=3.9
    conda activate pisa_ai
    ```

3.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

---

## 🚀 Usage (使用说明)

We provide a **Graphical User Interface (GUI)** for easy operation.

### Launch the Web App
Run the following command in your terminal:
```bash
streamlit run src/app.py