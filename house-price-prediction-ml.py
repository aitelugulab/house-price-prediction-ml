import pandas as pd
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    "area": [1000, 1500, 2000, 2500, 3000],
    "bedrooms": [2, 3, 3, 4, 4],
    "design": ["Basic", "Premium", "Premium", "Basic", "Premium"],
    "price": [50, 75, 90, 120, 150]
}

# Create DataFrame
df = pd.DataFrame(data)

# Encode 'design' as numeric (Basic=0, Premium=1)
df["design_encoded"] = df["design"].map({"Basic": 0, "Premium": 1})

# Split input & output
X = df[["area", "bedrooms", "design_encoded"]]
y = df["price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# 🔥 USER INPUT
try:
    area = float(input("Enter area (sq ft): "))
    bedrooms = int(input("Enter number of bedrooms: "))
    design = input("Enter design (Basic/Premium): ").strip().capitalize()

    if design not in ["Basic", "Premium"]:
        raise ValueError("Invalid design. Please enter 'Basic' or 'Premium'.")

    # Convert design to numeric
    design_encoded = 0 if design == "Basic" else 1

    # Wrap input in DataFrame to avoid warnings
    user_input = pd.DataFrame([[area, bedrooms, design_encoded]],
                              columns=["area", "bedrooms", "design_encoded"])

    # Prediction
    prediction = model.predict(user_input)
    print("\nPredicted House Price:", round(prediction[0], 2), "Lakhs")

except ValueError as e:
    print("Error:", e)
