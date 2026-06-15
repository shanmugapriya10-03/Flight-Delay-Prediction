import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_data(df):
    df = df.dropna().copy()

    le = LabelEncoder()
    for col in ['Airline', 'Origin', 'Destination']:
        df[col] = le.fit_transform(df[col])

    features = ['Airline', 'Origin', 'Destination',
                'Distance', 'DepHour', 'Month', 'WindSpeed']

    X = df[features]
    y_reg = df['ArrivalDelay']
    y_clf = (df['ArrivalDelay'] > 0).astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y_reg, y_clf, scaler, features
