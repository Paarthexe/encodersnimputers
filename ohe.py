import numpy as np
import pandas as pd

class OneHotEncoder:
    def __init__(self):
        self.categories = {}

    def fit(self, X):
        for column in X.columns:
            if X[column].dtype == 'object':
                self.categories[column] = sorted(X[column].dropna().unique())
        return self

    def transform(self, X):
        thingy = pd.DataFrame()
        for column in X.columns:
            if column in self.categories:
                for category in self.categories[column]:
                    thingy[category] = (X[column] == category).astype(int)
            else:
                thingy[column] = X[column]
        return thingy
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    
test = pd.DataFrame({
    'Color': ['Red', 'Blue', 'Green', 'Blue', 'Red', np.nan, 'Green', 'Red'],
    'Size': ['S', 'M', 'L', 'XL', np.nan, 'M', 'S', 'L']
})

print("Original DataFrame:\n")
print(test)

encoded_test = OneHotEncoder().fit_transform(test)

print("\nOne-Hot Encoded DataFrame:\n")
print(encoded_test)
                
