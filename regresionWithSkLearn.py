
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

train_data = pd.read_csv("data/train.csv") 
test_data = pd.read_csv("data/test.csv")    

numerical_features = train_data.select_dtypes(include=['int64', 'float64']).columns.tolist()
numerical_features.remove('SalePrice')  

X = train_data[numerical_features]
y = train_data['SalePrice']

X = X.fillna(X.mean())

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_val)
mse = mean_squared_error(y_val, y_pred)
print(f"Mean Squared Error: {mse}")


X_test = test_data[numerical_features].fillna(X.mean())
test_predictions = model.predict(X_test)