import numpy as np
import pandas as pd

class OrdinalEncoder:
    def __init__(self):
        self.categories = {}

    def fit(self, X):
        for column in X.columns:
            unique = sorted(X[column].dropna().unique())
            self.categories[column] = {value: i for i , value in enumerate(unique)}
        return self
    
    def transform(self, X):
        thingy = X.copy()
        for column in thingy.columns:
            pairs = self.categories[column]
            thingy[column] = thingy[column].map(pairs)
        return thingy

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X):
        thingy = X.copy()
        for column in thingy.columns:
            pairs = {v: k for k, v in self.categories[column].items()}
            thingy[column] = thingy[column].map(pairs)
        return thingy
    
test = pd.DataFrame({
    'Color': ['Red', 'Blue', 'Green', 'Blue', 'Red', np.nan, 'Green', 'Red']
})

print("Original DataFrame:\n")
print(test)

encoded_test = OrdinalEncoder().fit_transform(test)

print("\nEncoded DataFrame:\n")
print(encoded_test)

test_reversed = OrdinalEncoder().fit(test).inverse_transform(encoded_test)

print("\nReversed DataFrame:\n")
print(test_reversed)