import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Define the neural network model
class PINN(tf.keras.Model):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.hidden = []
        for width in layers[:-1]:
            self.hidden.append(tf.keras.layers.Dense(width, activation='tanh',
                                                    kernel_initializer='glorot_normal'))
        self.output_layer = tf.keras.layers.Dense(layers[-1], activation=None)

    def call(self, x):
        z = x
        for layer in self.hidden:
            z = layer(z)
        return self.output_layer(z)

# Define the loss function
def compute_loss(model, x_f, x_bc, u_bc):
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x_f)
        u_pred = model(x_f)
        u_x = tape.gradient(u_pred, x_f)
    u_xx = tape.gradient(u_x, x_f)
    del tape

    # Differential equation residual
    f = u_xx + (np.pi**2) * tf.sin(np.pi * x_f)

    # Boundary conditions
    u_bc_pred = model(x_bc)

    # Compute losses
    mse_f = tf.reduce_mean(tf.square(f))
    mse_bc = tf.reduce_mean(tf.square(u_bc_pred - u_bc))
    loss = mse_f + mse_bc
    return loss

# Generate training data
x_f = tf.convert_to_tensor(np.linspace(0, 1, 100).reshape(-1,1), dtype=tf.float32)
x_bc = tf.convert_to_tensor([[0.0], [1.0]], dtype=tf.float32)
u_bc = tf.convert_to_tensor([[0.0], [0.0]], dtype=tf.float32)

# Initialize model and optimizer
layers = [1, 20, 20, 20, 20, 20, 1]
model = PINN(layers)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
best_loss = float('inf')
best_weights = None

# Training loop
epochs = 5000
for epoch in range(epochs):
    with tf.GradientTape() as tape:
        loss = compute_loss(model, x_f, x_bc, u_bc)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    # Check for the lowest loss and save model weights
    if loss.numpy() < best_loss:
        best_loss = loss.numpy()
        best_weights = model.get_weights()

    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.numpy()}")

# Evaluation
x_test = np.linspace(0, 1, 100).reshape(-1,1).astype(np.float32)
x_test_tf = tf.convert_to_tensor(x_test, dtype=tf.float32)
u_pred = model(x_test_tf).numpy()
u_exact = np.sin(np.pi * x_test)
# Plotting
plt.figure(figsize=(10,6))
plt.plot(x_test, u_exact, label='Exact Solution', color='blue')
plt.plot(x_test, u_pred, 'r--', label='PINN Prediction')
plt.xlabel('x')
plt.ylabel('u(x)')
plt.legend()
plt.title('Solution of Second-Order ODE using PINN')
plt.show()
print(best_loss)