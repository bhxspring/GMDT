import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from IPython import display
import seaborn as sns
from pathlib import Path


def sampling(
    proportion, ground_truth):

    train = {}
    test = {}
    labels_loc = {}
    m = max(ground_truth)
    for i in range(m):
        indexes = [
            j for j, x in enumerate(ground_truth.ravel().tolist())
            if x == i + 1
        ]
        np.random.shuffle(indexes)
        labels_loc[i] = indexes
        if proportion != 1:
            nb_val = max(int((1 - proportion) * len(indexes)), 3)
        else:
            nb_val = 0
        train[i] = indexes[:nb_val]
        test[i] = indexes[nb_val:]
    train_indexes = []
    test_indexes = []
    for i in range(m):
        train_indexes += train[i]
        test_indexes += test[i]
    np.random.shuffle(train_indexes)
    np.random.shuffle(test_indexes)
    return train_indexes, test_indexes


def set_figsize(
    figsize=(3.5, 2.5)):
    display.set_matplotlib_formats('svg')
    plt.rcParams['figure.figsize'] = figsize


def classification_map(
    map, ground_truth, dpi, save_path):
    fig = plt.figure(frameon=False)
    fig.set_size_inches(ground_truth.shape[1] * 2.0 / dpi,
                        ground_truth.shape[0] * 2.0 / dpi)
    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.add_axes(ax)
    ax.imshow(map)
    fig.savefig(save_path, dpi=dpi)
    return 0


def list_to_colormap(x_list):
    y = np.zeros((x_list.shape[0], 3))
    for index, item in enumerate(x_list):
        if item == 0:
            y[index] = np.array([255, 0, 0]) / 255.
        if item == 1:
            y[index] = np.array([0, 255, 0]) / 255.
        if item == 2:
            y[index] = np.array([0, 0, 255]) / 255.
        if item == 3:
            y[index] = np.array([255, 255, 0]) / 255.
        if item == 4:
            y[index] = np.array([0, 255, 255]) / 255.
        if item == 5:
            y[index] = np.array([255, 0, 255]) / 255.
        if item == 6:
            y[index] = np.array([192, 192, 192]) / 255.
        if item == 7:
            y[index] = np.array([128, 128, 128]) / 255.
        if item == 8:
            y[index] = np.array([128, 0, 0]) / 255.
        if item == 9:
            y[index] = np.array([128, 128, 0]) / 255.
        if item == 10:
            y[index] = np.array([0, 128, 0]) / 255.
        if item == 11:
            y[index] = np.array([128, 0, 128]) / 255.
        if item == 12:
            y[index] = np.array([0, 128, 128]) / 255.
        if item == 13:
            y[index] = np.array([0, 0, 128]) / 255.
        if item == 14:
            y[index] = np.array([255, 165, 0]) / 255.
        if item == 15:
            y[index] = np.array([255, 215, 0]) / 255.
        if item == 16:
            y[index] = np.array([0, 0, 0]) / 255.
        if item == 17:
            y[index] = np.array([215, 255, 0]) / 255.
        if item == 18:
            y[index] = np.array([0, 255, 215]) / 255.
        if item == -1:
            y[index] = np.array([0, 0, 0]) / 255.
    return y


def generate_map_pdf(
    index_iter, all_iter, net, gt_hsi, Dataset, device, total_indices, path):
    pred_test = []
    for X, y in all_iter:
        #X = X.permute(0, 3, 1, 2)
        X = X.to(device)
        net.eval()
        pred_test.extend(net(X).cpu().argmax(axis=1).detach().numpy())
    gt = gt_hsi.flatten()
    x_label = np.zeros(gt.shape)
    for i in range(len(gt)):
        if gt[i] == 0:
            gt[i] = 17
            x_label[i] = 16
    gt = gt[:] - 1
    x_label[total_indices] = pred_test
    x = np.ravel(x_label)
    y_list = list_to_colormap(x)
    y_gt = list_to_colormap(gt)
    y_re = np.reshape(y_list, (gt_hsi.shape[0], gt_hsi.shape[1], 3))
    gt_re = np.reshape(y_gt, (gt_hsi.shape[0], gt_hsi.shape[1], 3))
    classification_map(y_re, gt_hsi, 600,
                       path  + '_iter' + str(index_iter) + '.pdf')
    gt_path = path + '_gt.pdf'
    if not os.path.exists(gt_path):
        classification_map(gt_re, gt_hsi, 600, gt_path)
    print('------Get classification maps successful-------')


def generate_map_pdf_GMDT(
        index_iter, gmdt_model, gt_hsi, Dataset, total_indices, all_features, path):
    """
    Generate classification map PDF using GMDT model predictions.
    This function uses pre-extracted features.

    Args:
        index_iter: Iteration index
        gmdt_model: Trained GMDT model
        gt_hsi: Ground truth HSI data
        Dataset: Dataset name
        total_indices: Indices of all samples
        all_features: Pre-extracted features for all samples
        path: Path to save the classification map
    """
    # Predict using GMDT
    pred_test = gmdt_model.predict(all_features)

    # Create classification map
    gt = gt_hsi.flatten()
    x_label = np.zeros(gt.shape)
    for i in range(len(gt)):
        if gt[i] == 0:
            gt[i] = 17
            x_label[i] = 16
    gt = gt[:] - 1
    x_label[total_indices] = pred_test
    x = np.ravel(x_label)
    y_list = list_to_colormap(x)
    y_gt = list_to_colormap(gt)
    y_re = np.reshape(y_list, (gt_hsi.shape[0], gt_hsi.shape[1], 3))
    gt_re = np.reshape(y_gt, (gt_hsi.shape[0], gt_hsi.shape[1], 3))

    classification_map(y_re, gt_hsi, 600,
                       path + '_GMDT_iter' + str(index_iter) + '.pdf')
    gt_path = path + '_gt.pdf'
    if not os.path.exists(gt_path):
        classification_map(gt_re, gt_hsi, 600, gt_path)
    print('------Get GMDT classification maps successful-------')


def plot_confusion_matrix_heatmap(
    confusion_matrix, class_names=None,save_path='confusion_matrix_heatmap.pdf',
    title='Confusion Matrix',cmap='Blues',normalize=False,fmt='d',figsize=(10, 8),
    fontsize=14,xlabel='Predicted Label',ylabel='True Label'):

    # Convert to numpy array
    cm = np.array(confusion_matrix)

    # Normalize if requested
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'

    # Create figure
    plt.figure(figsize=figsize)
    cm_df = pd.DataFrame(cm)
    cm_df.columns = range(1, cm.shape[1] + 1)
    cm_df.index = range(1, cm.shape[0] + 1)
    cm_df.columns = range(1, confusion_matrix.shape[1] + 1)

    # Plot heatmap
    ax = sns.heatmap(
        cm_df, annot=True, fmt=fmt, cmap=cmap,
        xticklabels=class_names if class_names else 'auto',
        yticklabels=class_names if class_names else 'auto',
        cbar_kws={'shrink': 0.8, 'label': 'Count' if not normalize else 'Proportion'},
        annot_kws={'size': fontsize},
        square=True, linewidths=0.5, linecolor='white')
    cbar = ax.collections[0].colorbar
    cbar.set_label(label='Count' if not normalize else 'Proportion', size=fontsize)

    # Set title and labels
    plt.title(title, fontsize=fontsize, fontweight='bold', pad=20)
    plt.xlabel(xlabel, fontsize=fontsize)
    plt.ylabel(ylabel, fontsize=fontsize)

    # Rotate x-axis labels if class names are provided
    if class_names:
        plt.xticks(rotation=45, ha='right', fontsize=fontsize)
        plt.yticks(rotation=0, fontsize=fontsize)
    else:
        plt.xticks(fontsize=fontsize)
        plt.yticks(fontsize=fontsize)

    # Adjust layout
    plt.tight_layout()

    # Ensure save directory exists
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Save figure
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()

    print(f"Confusion matrix heatmap saved to: {save_path}")

    return str(save_path)


def plot_class_distribution(
    train_labels, val_labels, test_labels, num_classes, save_path):
    """
    Plot class distribution for train, validation, and test sets
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(num_classes)
    width = 0.25

    # Calculate class distribution
    train_counts = np.bincount(train_labels, minlength=num_classes)
    val_counts = np.bincount(val_labels, minlength=num_classes)
    test_counts = np.bincount(test_labels, minlength=num_classes)

    # Create bars
    ax.bar(x - width, train_counts, width, label='Train', color='skyblue', edgecolor='black')
    ax.bar(x, val_counts, width, label='Validation', color='lightgreen', edgecolor='black')
    ax.bar(x + width, test_counts, width, label='Test', color='salmon', edgecolor='black')

    # Add labels and title
    ax.set_xlabel('Class', fontsize=14)
    ax.set_ylabel('Number of Samples', fontsize=14)
    ax.set_title(f'Class Distribution', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in range(num_classes)], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i in range(num_classes):
        if train_counts[i] > 0:
            ax.text(i - width, train_counts[i] + 0.5, str(train_counts[i]),
                    ha='center', va='bottom', fontsize=10)
        if val_counts[i] > 0:
            ax.text(i, val_counts[i] + 0.5, str(val_counts[i]),
                    ha='center', va='bottom', fontsize=10)
        if test_counts[i] > 0:
            ax.text(i + width, test_counts[i] + 0.5, str(test_counts[i]),
                    ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    # Save figure
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()

    print(f"Class distribution plot saved to: {save_path}")