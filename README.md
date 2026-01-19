# 🛡️ AI-Based Network Intrusion Detection System

This project implements an AI-based Network Intrusion Detection System (NIDS) using Machine Learning and Explainable AI techniques.

## 🔍 Features
- DDoS and anomaly detection using ML models
- Simulated real-time network traffic analysis
- Explainable AI using SHAP
- Optional AI SOC Analyst (Google Gemini)
- Interactive Streamlit dashboard

## 📊 Dataset
This project uses the CIC-IDS2017 dataset.
Due to size and licensing restrictions, the dataset is not included in this repository.

Dataset source:
https://www.unb.ca/cic/datasets/ids-2017.html

## 🛠️ Technologies Used
- Python 3.x
- Streamlit
- Scikit-learn
- SHAP
- Pandas
- NumPy

## ▶️ How to Run

1. Clone the repository:
```bash
git clone https://github.com/your-username/AI-Based-Network-Intrusion-Detection-System.git
cd AI-Based-Network-Intrusion-Detection-System
```

2. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
source venv/bin/activate  # On Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download the CIC-IDS2017 dataset and place it in the `data/` folder

5. Run the application:
```bash
streamlit run app.py
```

## 📂 Project Structure
```
AI_NIDS_Project/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── LICENSE               # MIT License
├── .gitignore            # Git ignore rules
├── data/
│   └── README.md         # Dataset information
└── models/
    └── .gitkeep          # Placeholder for trained models
```

## 🎓 Academic Use

This project was developed as part of a VOIS–AICTE academic submission.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

For more information, please contact the project maintainer.
