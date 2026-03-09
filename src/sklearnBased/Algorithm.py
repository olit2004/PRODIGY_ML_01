import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error



train_data = pd.read_csv("data/train.csv")
test_data = pd.read_csv("data/test.csv")



features = ["GrLivArea", "BedroomAbvGr", "FullBath"]

X = train_data[features]
y = train_data["SalePrice"]



X = X.fillna(X.mean())



X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)



model = LinearRegression()
model.fit(X_train, y_train)



y_pred = model.predict(X_val)


mse = mean_squared_error(y_val, y_pred)
print("Mean Squared Error:", mse)



X_test = test_data[features].fillna(X.mean())
test_predictions = model.predict(X_test)



plt.figure(figsize=(8,6))
plt.scatter(y_val, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")

plt.plot(
    [y_val.min(), y_val.max()],
    [y_val.min(), y_val.max()],
    linestyle="--"
)

plt.savefig("actual_vs_predicted.png")
plt.show()


# 2. Residual Error Plot
residuals = y_val - y_pred

plt.figure(figsize=(8,6))
plt.scatter(y_pred, residuals)

plt.axhline(0, linestyle="--")

plt.xlabel("Predicted Prices")
plt.ylabel("Residuals")
plt.title("Residual Error Plot")

plt.savefig("residual_plot.png")
plt.show()


# 3. Square Footage vs Price
plt.figure(figsize=(8,6))
plt.scatter(train_data["GrLivArea"], train_data["SalePrice"])

plt.xlabel("Square Footage")
plt.ylabel("Sale Price")
plt.title("Square Footage vs House Price")

plt.savefig("size_vs_price.png")
plt.show()