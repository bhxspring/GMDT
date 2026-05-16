import numpy as np
from sklearn.datasets import load_svmlight_file


def load_split_dataset(train_path, val_path, test_path, dataset):
    """
    Load pre-split training, validation, and test sets from libsvm files
    """
    # Load training set
    X_train, y_train = load_svmlight_file(train_path)
    X_train = X_train.toarray()

    # Load validation set
    X_val, y_val = load_svmlight_file(val_path)
    X_val = X_val.toarray()

    # Load test set
    X_test, y_test = load_svmlight_file(test_path)
    X_test = X_test.toarray()

    # Re-encode labels if negative values exist
    if np.any(y_train < 0) or np.any(y_val < 0) or np.any(y_test < 0):
        all_y = np.concatenate([y_train, y_val, y_test])
        unique_y = np.unique(all_y)
        mapping = {val: idx for idx, val in enumerate(unique_y)}
        y_train = np.array([mapping[val] for val in y_train])
        y_val = np.array([mapping[val] for val in y_val])
        y_test = np.array([mapping[val] for val in y_test])
        print(f"{dataset}: Labels re-encoded to: {np.unique(y_train)}")

    print(f"{dataset} - Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    return X_train, X_val, X_test, y_train, y_val, y_test