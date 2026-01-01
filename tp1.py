from sklearn.datasets import make_regression
import pandas as pd
import numpy as np

def gen_data(n_samples=100, n_features=10, noise=5):
    X, y, theta_star = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features,
        noise=noise,
        coef=True,
        #random_state=42
    )
    intercept = 7
    y = y + intercept
    theta_star = np.insert(theta_star, 0, intercept)
    #print(theta_star)
    X = np.column_stack([np.ones(n_samples), X])
    n,p = X.shape
    return X, y


def theta_hat(X, y):
    Xt = X.T
    return np.linalg.inv(Xt @ X) @ Xt @ y

def epsilon_hat(X, y, theta):
    return y - X @ theta_hat(X, y)

def loocv_naive(X, y):
    n = X.shape[0]
    errors = []
    for i in range(n):
        X_train = np.delete(X, i, axis=0) # permettre de supprimer la i-eme ligne
        y_train = np.delete(y, i, axis=0)   
        X_val = X[i, :].reshape(1, -1) # reshape pour garder la dimension 2D
        y_val = y[i]
        theta = theta_hat(X_train, y_train)
        y_pred = X_val @ theta
        errors.append((y_val - y_pred) ** 2)
    return np.mean(errors)

def loocv_op(X, y):
    n = X.shape[0]
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    h = np.diag(H)
    eps = epsilon_hat(X, y, theta_hat(X, y))
    errors = (eps / (1 - h)) ** 2
    return np.mean(errors)

def exec():
    X,y = gen_data(n_samples=50, n_features=10, noise=5)
    print("LOOCV naive:", loocv_naive(X, y))
    print("LOOCV optimisé:", loocv_op(X, y))

if __name__ == "__main__":
    exec()

