use ndarray::Array2;

/// Adam optimizer state for updating a two-dimensional parameter matrix.
///
/// It combines a smoothed average of past gradients with a smoothed average
/// of squared gradients to choose an adaptive update size for each parameter.
pub struct Adam {
    /// Decay rate for the first-moment (average-gradient) estimate.
    beta1: f32,
    /// Decay rate for the second-moment (average-squared-gradient) estimate.
    beta2: f32,
    /// Small value added to the denominator to prevent division by zero.
    epsilon: f32,
    /// Decoupled weight-decay strength applied alongside the gradient update.
    weight_decay: f32,
    /// Number of updates so far; used to correct the initially biased moments.
    timestep: usize,
    /// First-moment estimates, with the same shape as the parameter matrix.
    pub m: Array2<f32>,
    /// Second-moment estimates, with the same shape as the parameter matrix.
    pub v: Array2<f32>,
}

impl Adam {
    /// Creates an optimizer with zeroed moments for a parameter matrix.
    /// `shape` is `(rows, columns)` and should match parameters passed to [`step`](Self::step).
    pub fn new(shape: (usize, usize)) -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
            timestep: 0,
            m: Array2::zeros(shape),
            v: Array2::zeros(shape),
        }
    }

    /// Sets decoupled weight decay, treating negative strengths as zero.
    pub fn set_weight_decay(&mut self, weight_decay: f32) {
        self.weight_decay = weight_decay.max(0.0);
    }

    /// Updates `params` in place using same-shaped gradients and the learning rate `lr`.
    /// It updates and bias-corrects both running moments, optionally decays weights,
    /// then applies Adam; parameter and gradient shapes are `[rows, columns]`.
    pub fn step(&mut self, params: &mut Array2<f32>, grads: &Array2<f32>, lr: f32) {
        self.timestep += 1;
        self.m = &self.m * self.beta1 + &(grads * (1.0 - self.beta1));
        self.v = &self.v * self.beta2 + &(grads.mapv(|x| x * x) * (1.0 - self.beta2));

        // Correct zero-initialized moment estimates, especially during early updates.
        let m_hat = &self.m / (1.0 - self.beta1.powi(self.timestep as i32));
        let v_hat = &self.v / (1.0 - self.beta2.powi(self.timestep as i32));

        // Normalize the mean gradient by its estimated standard deviation.
        let update = m_hat / (v_hat.mapv(|x| x.sqrt()) + self.epsilon); // Element-wise adaptive update, stabilized by epsilon.

        // Apply weight decay before the parameter update
        if self.weight_decay != 0.0 {
            *params -= &(params.clone() * (lr * self.weight_decay));
        }
        *params -= &(update * lr);
    }
}
