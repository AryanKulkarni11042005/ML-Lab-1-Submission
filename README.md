# Titanic Survival Predictor

This project contains a Machine Learning model trained on the Titanic dataset, along with a Streamlit web application to interact with it.

## Prerequisites

This project uses [`uv`](https://github.com/astral-sh/uv) for dependency management. If you don't have it installed, you can install it via:

```bash
# On Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Running Locally

1. **Install Dependencies**
   ```bash
   uv sync
   ```

2. **Train the Model & Export**
   If you want to re-train the model and generate a new `titanic_model.pkl` and `confusion_matrix.png`, run:
   ```bash
   uv run train_and_export.py
   ```

3. **Run the Streamlit App**
   To start the web application globally locally:
   ```bash
   uv run streamlit run app.py
   ```
   This will open a browser window at `http://localhost:8501`.

## Deploying to Streamlit Community Cloud

Streamlit Community Cloud is the easiest way to deploy and share this application. It reads dependencies from `requirements.txt`.

1. **Commit to GitHub:** Ensure your `app.py`, `titanic_model.pkl`, `model_features.pkl`, and `requirements.txt` are pushed to a public (or private) GitHub repository.
2. **Sign up / Log in** to [Streamlit Community Cloud](https://share.streamlit.io/).
3. **Create a New App:** Click on "New app".
4. **Link Repository:** Select your GitHub repository, the branch, and the main file path (`app.py`).
5. **Deploy:** Click "Deploy" and wait a few moments for Streamlit to install dependencies from `requirements.txt` and launch the app!
