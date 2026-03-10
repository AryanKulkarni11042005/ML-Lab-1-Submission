import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pickle
import matplotlib.pyplot as plt

def main():
    print("Loading datasets...")
    train_data = pd.read_csv("train.csv")
    test_data = pd.read_csv("test.csv")

    print(f"Loaded train_data with shape: {train_data.shape}")
    print(f"Loaded test_data with shape: {test_data.shape}")

    # Combine datasets to ensure consistent feature engineering
    full_data = pd.concat([train_data, test_data])

    print("Preprocessing data...")
    # Fill missing values
    full_data["Age"] = full_data["Age"].fillna(full_data["Age"].median())
    full_data["Fare"] = full_data["Fare"].fillna(full_data["Fare"].median())

    # Get dummies for categorical features
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch"]
    full_data_encoded = pd.get_dummies(full_data[features])

    # Split back into train and test
    X = full_data_encoded.iloc[:len(train_data)]
    y = train_data["Survived"]

    print("Training RandomForest model...")
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
    model.fit(X, y)

    # Calculate predictions on training data to generate a confusion matrix
    y_pred = model.predict(X)
    
    print("Generating Confusion Matrix on Training Data...")
    cm = confusion_matrix(y, y_pred)
    print("Confusion Matrix:")
    print(cm)
    
    # Optional: Save plot of confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Died", "Survived"])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix on Training Data")
    plt.savefig("confusion_matrix.png")
    print("Saved confusion matrix image to 'confusion_matrix.png'")

    print("Exporting model to 'titanic_model.pkl'...")
    with open("titanic_model.pkl", "wb") as f:
        pickle.dump(model, f)
        
    # Also save the feature names used during training to ensure the inputs match
    with open("model_features.pkl", "wb") as f:
         pickle.dump(X.columns.tolist(), f)

    print("Model exported successfully!")

if __name__ == "__main__":
    main()
