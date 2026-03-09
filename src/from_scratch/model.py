"""
Simple Linear Regression from scratch
"""

import numpy as np

class LinearRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
        self.losses = []
    
    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        
        self.weights = np.zeros(n_features)
        self.bias = 0
        
      
        for i in range(self.iterations):
         
            y_pred = self.predict(X)
            
          
            loss = np.mean((y_pred - y) ** 2)
            self.losses.append(loss)
            
           
            dw = (2/n_samples) * np.dot(X.T, (y_pred - y))
            db = (2/n_samples) * np.sum(y_pred - y)
            
          
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        
        return self
    
    def score(self, X, y):
    
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    def rmse(self, X, y):
        
        y_pred = self.predict(X)
        return np.sqrt(np.mean((y - y_pred) ** 2))