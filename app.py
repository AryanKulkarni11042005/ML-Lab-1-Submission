import streamlit as st
import pandas as pd
import pickle

# Load the trained model and features
@st.cache_resource
def load_model():
    with open("titanic_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model_features.pkl", "rb") as f:
        features = pickle.load(f)
    return model, features

model, features_list = load_model()

def main():
    st.set_page_config(page_title="Titanic Survival Predictor", page_icon="")
    st.title(" Titanic Survival Predictor")
    st.write("Enter the passenger details below to predict if they would have survived the Titanic disaster.")

    # Input fields
    col1, col2 = st.columns(2)
    
    with col1:
        pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3], index=2, help="1 = 1st, 2 = 2nd, 3 = 3rd")
        sex = st.selectbox("Sex", ["male", "female"])
        age = st.slider("Age", 0.0, 100.0, 28.0)
        
    with col2:
        sibsp = st.number_input("Number of Siblings/Spouses Aboard (SibSp)", 0, 10, 0)
        parch = st.number_input("Number of Parents/Children Aboard (Parch)", 0, 10, 0)
        fare = st.number_input("Passenger Fare", 0.0, 600.0, 32.0)

    if st.button("Predict Survival", type="primary"):
        # Create a dataframe for the input
        input_data = pd.DataFrame({
            "Pclass": [pclass],
            "Sex": [sex],
            "Age": [age],
            "SibSp": [sibsp],
            "Parch": [parch],
            "Fare": [fare]
        })

        # One-hot encode the categorical 'Sex' variable to match training data
        input_encoded = pd.get_dummies(input_data, columns=['Sex'])
        
        # Ensure all columns required by the model are present and in the correct order
        # Missing columns (like an unseen category) get filled with 0 (False in pandas get_dummies usually, but we cast to int)
        for col in features_list:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
                
        # Reorder to match model expectations exactly
        input_encoded = input_encoded[features_list]

        # Make prediction
        prediction = model.predict(input_encoded)
        probability = model.predict_proba(input_encoded)

        st.divider()
        if prediction[0] == 1:
            st.success(f"###  The passenger is predicted to SURVIVE!")
            st.write(f"Confidence (Survival probability): **{probability[0][1]*100:.2f}%**")
        else:
            st.error(f"### The passenger is predicted to NOT SURVIVE.")
            st.write(f"Confidence (Death probability): **{probability[0][0]*100:.2f}%**")

    st.divider()
    st.caption("Model trained on the famous Titanic dataset using a Random Forest Classifier. Please note that this is just a predictive model based on historical data patterns.")

if __name__ == "__main__":
    main()
