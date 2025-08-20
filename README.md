# Physics-Informed Neural Networks (PINNs) for Solving the Legendre Differential Equation

## 📌 Project Overview
This project explores the use of **Physics-Informed Neural Networks (PINNs)** to solve the **Legendre Differential Equation**, a second-order ODE widely used in physics and mathematics (especially in problems involving spherical symmetry, quantum mechanics, and electrostatics).

Instead of relying solely on analytical or numerical methods, this project leverages **deep learning** to approximate solutions while enforcing physical laws directly in the training process.

---

## 🔬 Problem Statement
The Legendre Differential Equation is given by:

$$
(1 - x^2)\frac{d^2y}{dx^2} - 2x \frac{dy}{dx} + n(n+1)y = 0
$$

where \(n\) is an integer parameter.

Solving this analytically becomes increasingly complex for higher orders. This project demonstrates how **PINNs** can effectively approximate solutions and compare them against known analytical Legendre polynomials.

---

## 🌟 Benefits of the Legendre Differential Equation
The Legendre differential equation and its polynomial solutions play a **crucial role in mathematics, physics, and engineering**. Some key benefits include:

- **Orthogonal Basis Functions**  
  Legendre polynomials form an orthogonal basis on the interval \([-1,1]\), which makes them highly useful in **approximation theory**, **Fourier–Legendre expansions**, and **spectral methods**.

- **Spherical Symmetry Problems**  
  They naturally appear in solving **Laplace’s equation** and **Poisson’s equation** in spherical coordinates, which are fundamental in **electrostatics**, **gravitational fields**, and **quantum mechanics**.

- **Boundary Value Problems**  
  Legendre polynomials satisfy specific boundary conditions (\(y(\pm 1)\) finite), making them ideal for **boundary value problems** in applied mathematics.

- **Stability and Accuracy**  
  The recurrence relations and well-defined orthogonality lead to stable numerical methods in **computational physics**.

- **Wide Applications**  
  Used in **signal processing, numerical integration (Gauss–Legendre quadrature)**, **wave propagation**, and **scattering theory**.

---

## 🎯 Objectives
- Implement a PINN to solve the Legendre Differential Equation for various values of \(n\).
- Compare the PINN solutions with analytical solutions.
- Evaluate convergence and stability of the approach.
- Explore the effectiveness of neural networks in solving ODEs.

---

## ⚙️ Methodology
1. **Model Architecture**: Multi-layer feedforward neural network with `tanh` activation.
2. **Loss Function**: Combination of residual loss (PDE residual) and boundary condition loss.
3. **Training**: Gradient-based optimization using Adam.
4. **Evaluation**: Compare PINN outputs against analytical Legendre polynomials.

---

## 📊 Results
- PINNs successfully approximate Legendre polynomial solutions.
- Demonstrated convergence of the loss function during training.
- Visualizations show close agreement between analytical and predicted solutions.

---

## 📂 Implementation
The implementation includes:
- Python, TensorFlow, NumPy, Matplotlib
- PINN class definition
- Loss function enforcing PDE and boundary conditions
- Training loop with Adam optimizer
- Plotting predicted vs analytical solutions

---

