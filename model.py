import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# Load dataset
df = pd.read_csv("construction_cost_dataset.csv")

# Features and Target
X = df[["Area", "Floors", "Location", "Material"]]
y = df["Total_Cost"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Mean Absolute Error:", metrics.mean_absolute_error(y_test, y_pred))
print("R2 Score:", metrics.r2_score(y_test, y_pred))
print("Accuracy:", metrics.r2_score(y_test, y_pred) * 100, "%")

print("\n--- Enter Details for Prediction ---")
try:
    u_area = float(input("Enter Area (sqft): "))
    u_floors = int(input("Enter Number of Floors (1-3): "))
    u_loc = int(input("Enter Location (0:Rural, 1:Semi-Urban, 2:Urban, 3:Metro): "))
    u_mat = int(input("Enter Material (0:Economy, 1:Standard, 2:Premium): "))

    # Example prediction
    user_input = pd.DataFrame([[u_area, u_floors, u_loc, u_mat]], columns=X.columns)
    predicted_cost = model.predict(user_input)[0]
    print(f"\nPredicted Construction Cost: ₹{predicted_cost:,.2f}")

    def cost_breakdown(total_cost):
        breakdown = {
            "Foundation": total_cost * 0.15,
            "Superstructure": total_cost * 0.35,
            "Finishing": total_cost * 0.20,
            "Electrical & Plumbing": total_cost * 0.15,
            "Roofing & Flooring": total_cost * 0.15
        }
        return breakdown

    breakdown_data = cost_breakdown(predicted_cost)

    print("\n--- Cost Breakdown ---")
    for component, amount in breakdown_data.items():
        print(f"{component:20}: ₹{amount:,.2f}")
except ValueError:
    print("Invalid input. Please enter numerical values.")