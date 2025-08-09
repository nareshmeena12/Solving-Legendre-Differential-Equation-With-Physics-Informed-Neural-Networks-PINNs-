import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Define the neural network model
class PINN(tf.keras.Model):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.hidden = []
        for width in layers[:-1]:
            self.hidden.append(tf.keras.layers.Dense(width,
                                                    activation='tanh',
                                                    kernel_initializer='glorot_normal'))
        self.output_layer = tf.keras.layers.Dense(layers[-1], activation=None)

    def call(self, x):
        z = x
        for layer in self.hidden:
            z = layer(z)
        return self.output_layer(z)

# Define the residual of the Legendre differential equation
def compute_loss(model, x_f, x_bc, u_bc, n):
    with tf.GradientTape(persistent=True) as tape2:
        tape2.watch(x_f)
        with tf.GradientTape(persistent=True) as tape1:
            tape1.watch(x_f)
            u_pred = model(x_f)
        u_x = tape1.gradient(u_pred, x_f)
    u_xx = tape2.gradient(u_x, x_f)
    del tape1, tape2

    # Residual of the Legendre differential equation
    f = (1 - x_f**2) * u_xx - (2 * x_f * u_x) + (n * (n + 1) * u_pred)

    # Boundary conditions
    u_bc_pred = model(x_bc)

    # Compute losses
    mse_f = tf.reduce_mean(tf.square(f))
    mse_bc = tf.reduce_mean(tf.square(u_bc_pred - u_bc))
    loss = mse_f + mse_bc
    return loss

# Generate training data
x_f = tf.convert_to_tensor(np.linspace(-1, 1, 100).reshape(-1, 1), dtype=tf.float32)
x_bc = tf.convert_to_tensor([[-1.0], [1.0]], dtype=tf.float32)
u_bc = tf.convert_to_tensor([[1.0], [1.0]], dtype=tf.float32)  # Boundary conditions for n=2 [1] and [1]

# Initialize model and optimizer
n = 2# Change this for different Legendre polynomials
layers = [1,256,128,128,64,1] #for n=2; layers = [1,16,16,16,1]
model = PINN(layers)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

# Training loop
epochs = 5000
for epoch in range(epochs):
    with tf.GradientTape() as tape:
        loss = compute_loss(model, x_f, x_bc, u_bc, n)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.numpy()}")

# Evaluation
x_test = np.linspace(-1, 1, 100).reshape(-1, 1).astype(np.float32)
x_test_tf = tf.convert_to_tensor(x_test, dtype=tf.float32)
u_pred = model(x_test_tf).numpy()

# Exact solution for Legendre polynomial P_n(x)
def legendre_poly(n, x):
    return np.polynomial.legendre.Legendre.basis(n)(x)

u_exact = legendre_poly(n, x_test)

# Plotting exact vs predicted
plt.figure(figsize=(10, 6))
plt.plot(x_test, u_exact, label=f'Exact Solution (Legendre P_{n})', color='blue')
plt.plot(x_test, u_pred, 'r--', label='PINN Predicted Solution', color='red')
plt.xlabel('x')
plt.ylabel('y(x)')
plt.legend()
plt.title(f'Exact vs PINN Predicted Solution for Legendre Differential Equation (n={n})')
plt.show()
