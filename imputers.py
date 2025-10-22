import numpy as np
import pandas as pd

test = pd.DataFrame({
    'A': [1, 2, np.nan, 4, 5, np.nan, 7, 8, 9, 10, np.nan, 12, 13, 14, 15, 16, 17],
    'B': [np.nan, 1.5, 2.5, np.nan, 4.5, 5.5, np.nan, 7.5, 8.5, 9.5, 10.5, np.nan, 12.5, 13.5, 14.5, 15.5, 16.5],
    'C': [10, np.nan, np.nan, 40, 50, 60, np.nan, 80, 90, np.nan, 110, 120, np.nan, 140, 150, 160, 170],
    'D': [np.nan]*16 + [1],
    'E': [5]*17
})

class MyImputer:
    def __init__(self, strategy = 'mean'):
        if strategy not in ['mean', 'median', 'mode']:
            raise ValueError("Strategy must be 'mean', 'median', or 'mode'")
        self.strategy = strategy
        self.fillValues = None
    
    def fit(self, X):
        x_values = X.values
        n_features = x_values.shape[1]
        fillvalues = []

        for i in range(n_features):
            col = x_values[:, i]
            mask = np.isfinite(col)

            if not np.any(mask):
                fillvalues.append(0)
                continue

            if self.strategy == 'mean':
                fillvalues.append(np.mean(col[mask]))
            elif self.strategy == 'median':
                fillvalues.append(np.median(col[mask]))
            elif self.strategy == 'mode':
                values, counts = np.unique(col[mask], return_counts=True)
                fillvalues.append(values[np.argmax(counts)])
        self.fillValues = fillvalues
        return self

    def transform(self, X):
        if self.fillValues is None:
            raise NotImplementedError("Fit the imputer first.")
        thingamajig = X.copy()
        for i, col in enumerate(thingamajig.columns):
            thingamajig[col] = thingamajig[col].fillna(self.fillValues[i])
        return thingamajig

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

print("Original DataFrame:\n")
print(test)

imputer = MyImputer(strategy='median')
imputed_test = imputer.fit_transform(test)
print("\nImputed DataFrame:\n")
print(imputed_test)