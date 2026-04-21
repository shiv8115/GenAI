import os
import numpy as np
from sklearn.metrics import adjusted_rand_score

from utils import load_config, generate_synthetic_data, plot_data, plot_convergence
from model import GMM

def main():
    config = load_config('config.yaml')

    # Setup output directory
    os.makedirs(config['paths']['outputs_dir'], exist_ok=True)

    # Generate synthetic data
    data, true_labels = generate_synthetic_data(
        config['data']['n_samples'],
        config['data']['n_clusters'],
        config['data']['random_state']
    )

    # Plot ground truth
    plot_data(data, true_labels, 'Ground Truth Clusters',
              os.path.join(config['paths']['outputs_dir'], 'ground_truth.png'))

    # Fit GMM
    gmm = GMM(
        n_components=config['model']['n_components'],
        max_iter=config['model']['max_iter'],
        tol=config['model']['tol']
    )

    log_likelihoods = gmm.fit(data)
    predicted_labels = gmm.predict(data)

    # Plot predicted clusters
    plot_data(data, predicted_labels, 'GMM Predicted Clusters',
              os.path.join(config['paths']['outputs_dir'], 'predicted_clusters.png'))

    # Plot convergence
    plot_convergence(log_likelihoods,
                     os.path.join(config['paths']['outputs_dir'], 'convergence.png'))

    # Calculate metrics
    ari = adjusted_rand_score(true_labels, predicted_labels)
    print(f'Adjusted Rand Index: {ari:.4f}')

    # Compare with sklearn
    from sklearn.mixture import GaussianMixture
    sklearn_gmm = GaussianMixture(n_components=config['model']['n_components'], random_state=42)
    sklearn_labels = sklearn_gmm.fit_predict(data)
    sklearn_ari = adjusted_rand_score(true_labels, sklearn_labels)
    print(f'Sklearn GMM ARI: {sklearn_ari:.4f}')

    # Save results
    with open(os.path.join(config['paths']['outputs_dir'], 'results.txt'), 'w') as f:
        f.write(f'Custom GMM ARI: {ari:.4f}\n')
        f.write(f'Sklearn GMM ARI: {sklearn_ari:.4f}\n')
        f.write(f'Final log-likelihood: {log_likelihoods[-1]:.4f}\n')

if __name__ == '__main__':
    main()