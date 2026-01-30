import tensorflow as tf
import pandas as pd
import numpy as np


data = pd.read_csv('data.csv')

data = data.dropna()

y_data = data['admit'].values
x_data = []

for i, row in data.iterrows(): 
    x1 = row['gre']
    x2 = row['gpa']
    x3 = row['rank']
    x_data.append([x1, x2, x3])







model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(64, activation='tanh'),
    tf.keras.layers.Dense(128, activation='tanh'), 
    tf.keras.layers.Dense(64, activation='tanh'), 
    tf.keras.layers.Dense(1, activation='sigmoid'),
 ])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.fit(np.array(x_data), np.array(y_data), epochs=100)

model.save('admission_model.h5')