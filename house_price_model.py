import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

data = {
    'Area': [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500],
    'Rooms': [2, 3, 3, 4, 4, 5, 5, 6],
    'Bathrooms': [1, 2, 2, 3, 3, 4, 4, 5],
    'Price': [150000, 200000, 250000, 320000, 400000, 450000, 500000, 600000]
}

df = pd.DataFrame(data)

X = df[['Area', 'Rooms', 'Bathrooms']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, "house_price_model.pkl")
print("✅ Model saved as house_price_model.pkl")
