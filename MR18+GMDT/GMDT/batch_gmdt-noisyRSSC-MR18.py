import os
import pickle
from module_load_split_dataset import load_split_dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score
import time
from module_GMDT import *
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

if __name__ == "__main__":

    # Hyperparameter search space
    min_samples_split_values = [2, 5, 10, 15, 20]
    alpha_values = [0.01, 0.025, 0.05, 0.1, 0.15]

    datasets = ['UCM']
    directory = 'data2-noisyRSSC'
    str_suffix = 'MR18'

    # For storing best results
    best_results = []

    for dataset_idx, dataset in enumerate(datasets):
        print(f"\n{'=' * 60}")
        print(f"Processing dataset: {dataset}")
        print(f"{'=' * 60}")

        # Load pre-split data (train, validation, test)
        train_path = f"../{directory}/z_txt_dat_{str_suffix}/dat_{dataset}_cnn_train.libsvm"
        val_path = f"../{directory}/z_txt_dat_{str_suffix}/dat_{dataset}_cnn_val.libsvm"
        test_path = f"../{directory}/z_txt_dat_{str_suffix}/dat_{dataset}_cnn_test.libsvm"

        X_train, X_val, X_test, y_train, y_val, y_test = load_split_dataset(
            train_path, val_path, test_path, dataset)

        best_val_acc = 0
        best_alpha_val = None
        best_min_samples_val = None
        best_model = None
        best_test_results = None

        # Start training time measurement (includes hyperparameter tuning on validation set)
        train_start_time = time.time()

        # Grid search over hyperparameters
        for alpha in alpha_values:
            for min_samples in min_samples_split_values:
                print(f"\nTraining with alpha={alpha}, min_samples_split={min_samples}")

                # Train model on training set
                model = GMDT(alpha=alpha, min_samples_split=min_samples)
                model.fit(X_train, y_train)

                # Validate on validation set
                y_val_pred = model.predict(X_val)
                val_accuracy = accuracy_score(y_val, y_val_pred)

                print(f"Validation Accuracy: {val_accuracy:.4f}")

                # Track best model based on validation accuracy
                if val_accuracy >= best_val_acc:
                    best_val_acc = val_accuracy
                    best_alpha_val = alpha
                    best_min_samples_val = min_samples
                    best_model = model
                    print(f"*** New best model found! ***")

        # End training time measurement
        train_total_time = time.time() - train_start_time

        # Start test time measurement (only prediction on test set)
        test_start_time = time.time()

        # Evaluate best model on test set
        y_test_pred = best_model.predict(X_test)

        # End test time measurement
        test_total_time = time.time() - test_start_time
        test_total_time_ms = test_total_time * 1000  # Convert to milliseconds

        # Calculate test metrics
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred, average='macro')
        test_recall = recall_score(y_test, y_test_pred, average='macro')
        classes, class_counts = np.unique(y_test, return_counts=True)
        recall_per_class = recall_score(y_test, y_test_pred, average=None)
        test_f1 = 2 * (test_precision * test_recall) / (test_precision + test_recall) if (
            test_precision + test_recall) > 0 else 0

        # Get tree structure statistics
        stats = analyze_GMDT_structure(best_model.root)

        # Store best results
        print(f"\n{'=' * 50}")
        print(f"Results for {dataset}:")
        print(f"Best hyperparameters: alpha={best_alpha_val}, min_samples_split={best_min_samples_val}")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        print(f"Training time (including validation tuning): {train_total_time:.4f} seconds")
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Test time: {test_total_time_ms:.2f} ms")
        print(f"{'=' * 50}")

        best_results.append({
            'Dataset': dataset,
            'Best_alpha': best_alpha_val,
            'Best_min_samples_split': best_min_samples_val,
            'Best_validation_accuracy': best_val_acc,
            'Training_Time_seconds': train_total_time,
            'Test_Accuracy': test_accuracy,
            'Test_Precision': test_precision,
            'Test_Recall': test_recall,
            'class_counts': class_counts,
            'recall_per_class': recall_per_class,
            'Test_F1': test_f1,
            'Test_Time_seconds': test_total_time,
            'Test_Time_ms': test_total_time_ms,
            'Tree_Depth': stats['max_depth'],
            'Num_Leaves': stats['leaf_nodes'],
            'Num_Splits': stats['split_nodes']
        })

        # Save the best GMDT model
        dir_path = f"./z_models_gmdt_{str_suffix}"
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
        with open(f"{dir_path}/gmdt_{dataset}_best.pkl", 'wb') as f:
            pickle.dump(best_model, f)
        print(f"Best model saved to {dir_path}/gmdt_{dataset}_best.pkl")

    # Save best results to Excel
    dir_path = "./z_results"
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    df_best = pd.DataFrame(best_results)
    df_best.to_excel(f"{dir_path}/z_results_gmdt_noisyRSSC-{str_suffix}_best.xlsx", index=False)

    print(f"\n{'=' * 60}")
    print("Summary of best results:")
    print(f"{'=' * 60}")
    print(df_best.to_string())

    # Save best results as CSV for easy viewing
    df_best.to_csv(f"{dir_path}/z_results_gmdt_noisyRSSC-{str_suffix}_best.csv", index=False)
    print(f"\nResults saved to {dir_path}/")