import tensorflow as tf

print("TensorFlow:", tf.__version__)

print("\nPhysical Devices:")
print(tf.config.list_physical_devices())

a = tf.random.normal((1000, 1000))
b = tf.random.normal((1000, 1000))

c = tf.matmul(a, b)

print("\nResult Shape:")
print(c.shape)

print("\nDONE")