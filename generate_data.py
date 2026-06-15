import pandas as pd
import numpy as np

np.random.seed(42)
n = 10000

airlines = ['AA', 'UA', 'DL', 'SW', 'NK']
origins  = ['JFK', 'ORD', 'ATL', 'DFW', 'LGA']
dests    = ['LAX', 'MIA', 'SFO', 'SEA', 'BOS']

df = pd.DataFrame({
    'Airline':      np.random.choice(airlines, n),
    'Origin':       np.random.choice(origins, n),
    'Destination':  np.random.choice(dests, n),
    'Distance':     np.random.randint(200, 3000, n),
    'DepHour':      np.random.randint(5, 23, n),
    'Month':        np.random.randint(1, 13, n),
    'WindSpeed':    np.random.randint(0, 60, n),
    'ArrivalDelay': np.random.randint(-10, 120, n)
})

df.to_csv('data/flights.csv', index=False)
print("Dataset created successfully!")
print(df.head())