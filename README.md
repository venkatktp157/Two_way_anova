# 📊 TWO WAY ANOVA

An interactive Streamlit application for performing **Two-Way ANOVA without replication** (Randomized Complete Block Design). This tool allows for dynamic variable selection and provides AI-powered statistical inference via Groq LLM.

## ✨ Features
*   **Dynamic Scaling:** Choose between 3–12 Treatment variables and 2–10 Blocking variables.
*   **Interactive Visuals:** Marginal means plots powered by Plotly.
*   **AI Inference:** Integration with Groq (Mixtral-8x7b) for natural language results.
*   **Statistical KPIs:** Includes F-stats, P-values, Critical Values, and Effect Size ($\eta^2$).

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/anova-insight-pro.git](https://github.com/your-username/Two_way_anova.git)
   cd Two_way_anova

pip install -r requirements.txt

2. **Set up your Environment:**
   Create a `.env` file in the root directory and add your Groq API key:
   ```text
   GROQ_API_KEY=your_actual_key_here

3. streamlit run main.py

## 📈 Methodology
This app utilizes the **Scipy.stats** library for F-distribution calculations. Because the model has no replication, it uses the interaction term as the denominator (Error Mean Square) to test for the significance of main effects.

4. ## Sample CSV data

        Treatment_1 Treatment_2 Treatment_3 Treatment_4
Block_1  52.41       48.12       60.33       45.10
Block_2  55.20       50.05       58.90       47.32
Block_3  49.88       46.55       61.12       44.89

5. ## File structure

Two_way_anova/
├── .env               # Your private API keys (Groq)
├── .gitignore         # Prevents sensitive files from being uploaded
├── main.py             # The main Streamlit application code
├── requirements.txt   # List of Python dependencies
└── README.md          # Project documentation and setup guide

6. ## Post Hoc tests
if columns(treatments) are significant then a post hoc test is conducted further and LLM will provide additional insights and suggested improvements.
if not significant then no post hoc test is carried out, LLM then infers general insights based on outcomes.