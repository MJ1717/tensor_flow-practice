import tensorflow as tf

height = 170
size = 260

a = tf.Variable(0.1)
b = tf.Variable(0.2)


def loss_function():
     prediction = height * a + b
     return tf.square(260 - prediction)


opt = tf.keras.optimizers.Adam(learning_rate=0.01)



for i in range(200):
    opt.minimize(loss_function, var_list=[a, b])

print("a:", a.numpy(), "b:", b.numpy())