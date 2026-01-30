import tensorflow as tf
import numpy as np

# Load the saved model
model = tf.keras.models.load_model('admission_model.h5')

# Make predictions directly
predict_value = model.predict(np.array([[320, 3.5, 2]]))

print("Predicted admit probability:", predict_value)