import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

def train_and_save():
    try:
        print("Loading dataset...")
        df = pd.read_csv("construction_cost_dataset.csv")
        
        # Features and Target according to previous analysis
        X = df[["Area", "Floors", "Location", "Material"]]
        y = df["Total_Cost"]
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train
        print("Training model...")
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Evaluate to ensure it's good
        score = model.score(X_test, y_test)
        print(f"Model trained! R2 Score: {score:.4f}")
        
        # Save model
        with open("construction_model.pkl", "wb") as f:
            pickle.dump(model, f)
            
        print("Model successfully saved as 'construction_model.pkl'!")
    except Exception as e:
        print(f"Error occurred: {e}")

if __name__ == "__main__":
    train_and_save()
