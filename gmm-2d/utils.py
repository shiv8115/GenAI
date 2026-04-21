import yaml
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def generate_synthetic_data(n_samples, n_clusters, random_state=42):
    np.random.seed(random_state)
    data = []
    true_labels = []

    # Generate data from different Gaussians
    for i in range(n_clusters):
        mean = np.random.uniform(-5, 5, 2)
        cov = np.random.uniform(0.5, 2, (2, 2))
        cov = np.dot(cov, cov.T)  # Make positive definite

        cluster_data = np.random.multivariate_normal(mean, cov, n_samples // n_clusters)
        data.append(cluster_data)
        true_labels.extend([i] * (n_samples // n_clusters))

    data = np.vstack(data)
    true_labels = np.array(true_labels)

    return data, true_labels

def plot_data(data, labels, title, save_path):
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(data[:, 0], data[:, 1], c=labels, cmap='viridis', alpha=0.6)
    plt.colorbar(scatter)
    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.savefig(save_path)
    plt.close()

def plot_convergence(log_likelihoods, save_path):
    plt.figure(figsize=(8, 6))
    plt.plot(log_likelihoods)
    plt.title('Log-Likelihood Convergence')
    plt.xlabel('Iteration')
    plt.ylabel('Log-Likelihood')
    plt.savefig(save_path)
    plt.close()