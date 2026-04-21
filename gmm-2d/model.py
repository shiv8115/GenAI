import numpy as np
from scipy.stats import multivariate_normal

class GMM:
    def __init__(self, n_components, max_iter=100, tol=1e-3, random_state=42):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        np.random.seed(random_state)

    def initialize_parameters(self, X):
        n_samples, n_features = X.shape

        # Initialize means randomly
        self.means = X[np.random.choice(n_samples, self.n_components, replace=False)]

        # Initialize covariances as identity matrices
        self.covariances = np.array([np.eye(n_features)] * self.n_components)

        # Initialize weights uniformly
        self.weights = np.ones(self.n_components) / self.n_components

    def e_step(self, X):
        n_samples = X.shape[0]
        self.responsibilities = np.zeros((n_samples, self.n_components))

        for k in range(self.n_components):
            self.responsibilities[:, k] = self.weights[k] * multivariate_normal.pdf(
                X, mean=self.means[k], cov=self.covariances[k]
            )

        # Normalize responsibilities
        row_sums = self.responsibilities.sum(axis=1, keepdims=True)
        self.responsibilities /= row_sums

    def m_step(self, X):
        n_samples = X.shape[0]

        for k in range(self.n_components):
            resp_k = self.responsibilities[:, k]
            total_resp = resp_k.sum()

            # Update weights
            self.weights[k] = total_resp / n_samples

            # Update means
            self.means[k] = (X * resp_k[:, np.newaxis]).sum(axis=0) / total_resp

            # Update covariances
            diff = X - self.means[k]
            self.covariances[k] = (resp_k[:, np.newaxis, np.newaxis] * np.einsum('ij,ik->ijk', diff, diff)).sum(axis=0) / total_resp

    def compute_log_likelihood(self, X):
        log_likelihood = 0
        for i, x in enumerate(X):
            likelihood = 0
            for k in range(self.n_components):
                likelihood += self.weights[k] * multivariate_normal.pdf(x, mean=self.means[k], cov=self.covariances[k])
            log_likelihood += np.log(likelihood)
        return log_likelihood

    def fit(self, X):
        self.initialize_parameters(X)
        log_likelihoods = []

        for iteration in range(self.max_iter):
            self.e_step(X)
            self.m_step(X)

            log_likelihood = self.compute_log_likelihood(X)
            log_likelihoods.append(log_likelihood)

            if iteration > 0 and abs(log_likelihood - log_likelihoods[-2]) < self.tol:
                break

        return log_likelihoods

    def predict(self, X):
        self.e_step(X)
        return np.argmax(self.responsibilities, axis=1)