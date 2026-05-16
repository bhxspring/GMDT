import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


class Node:
    def __init__(self, y):
        self.numClasses = len(np.unique(y))
        self.children = []  # 多分支子节点列表
        self.centroids = []  # 多个质心
        self.is_leaf = False
        self.leaf_centroid = None
        self.predicted_class = None
        self.depth = 0


class GMeans:
    def __init__(self, significance=0.05, k_min=1, k_max=np.inf):
        """
        This code is modified from the following paper:
        Hamerly, G., & Elkan, C.P. (2003). Learning the k in k-means. Neural Information Processing Systems.
        """
        self.k_min = k_min
        self.k_max = k_max
        # Significance level for the Anderson-Darling test
        self.significance = significance

    def fit_predict(self, X: np.ndarray):

        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        labels, centroids = self._initialize_centers(X)
        k = self.k_min

        while k < self.k_max:
            k_old = k

            # For each label cluster see if it can be split based in the significance level
            for label in range(k):

                # Get the data points for the current cluster
                X_cluster = X[labels == label]

                # If there aren't enough data points, skip
                if X_cluster.shape[0] < 2:
                    continue
                # Split cluster into two clusters
                _, centroids_cluster = self._split_cluster(X_cluster, centroids[label])
                # Project data form cluster onto resulting connection axis
                v = centroids_cluster[1] - centroids_cluster[0]
                X_projected = np.dot(X_cluster, v) / np.linalg.norm(v)
                # Anderson-Darling statistical magnitude and critical values
                result = stats.anderson(X_projected, dist='norm')

                # Test the null hypothesis that a sample is drawn from a normal distribution.
                # H0: The data around the center are sampled from a gaussian distribution
                # H1: The data around the center are not sampled from a gaussian distribution
                reject_null_hypothesis = result.statistic > result.critical_values[
                    result.significance_level == self.significance * 100]

                if reject_null_hypothesis:
                    # If the null hypothesis is rejected, the cluster is split
                    # The new cluster centers are the centroids of the two new clusters
                    centroids[0] = centroids_cluster[0]
                    centroids = np.append(centroids, [centroids_cluster[1]],
                                          axis=0)  # Add the new 2 centroid to the list
                    k += 1
                    if k >= self.k_max:
                        break

            # Prepare for the next iteration
            kmeans = KMeans(n_clusters=k, init=centroids)
            labels = kmeans.fit_predict(X)
            centroids = kmeans.cluster_centers_
            # If k does not change, stop
            if k_old == k:
                break
        centroids = scaler.inverse_transform(centroids)
        return labels, centroids

    def _initialize_centers(self, X: np.ndarray):
        # Initialize the initial set of centroids C
        # The initial center is the centroid of the data
        centroids = np.mean(X, axis=0).reshape(1, -1)
        if self.k_min == 1:
            labels = np.zeros(X.shape[0])
        else:
            pca = PCA()
            pca.fit(X)
            components = pca.components_
            kmeans = KMeans(n_clusters=self.k_min, init=centroids - components[:self.k_min, :])
            labels = kmeans.fit_predict(X)
            centroids = kmeans.cluster_centers_

        return labels, centroids

    @staticmethod
    def _split_cluster(X_cluster, old_centroid):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_cluster)
        pca = PCA(n_components=1)
        pca.fit(X_scaled)
        max_principal_component = pca.components_[0]
        eigenvalues = pca.explained_variance_[0]
        vector_m = max_principal_component * np.sqrt(2 * eigenvalues / np.pi)
        tmp_centroid = np.array([old_centroid - vector_m, old_centroid + vector_m])

        kmeans = KMeans(n_clusters=2, init=tmp_centroid)
        labels = kmeans.fit_predict(X_cluster)
        centroids = kmeans.cluster_centers_
        return labels, centroids


class GMDT:
    def __init__(self, alpha=0.05, min_samples_split=10):
        self.root = None
        self.alpha = alpha
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        self.root = Node(y)
        self._build_tree(self.root, X, y, depth=0)
        return self

    def _build_tree(self, node, X, y, depth):
        # 若满足条件，则生成叶节点，否则递归构建决策树
        if node.numClasses == 1 or len(X) < self.min_samples_split:
            node.is_leaf = True
            node.leaf_centroid = np.mean(X, axis=0)
            if len(y) > 0:
                node.predicted_class = np.argmax(np.bincount(y.astype(int)))
            return
        else:
            """递归构建决策树"""
            gmeans = GMeans(significance=self.alpha, k_min=1, k_max=self.root.numClasses)
            labels_gmeans, centroids = gmeans.fit_predict(X)
            node.centroids = centroids
            # 若该节点G-means无法分裂，则用真实类别均值作为初始进行Kmeans得到labels_gmeans和centroids
            k = len(centroids)
            if k == 1:
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                init_centroids = self._initialize_centroids(X_scaled)
                kmeans = KMeans(n_clusters=2, init=init_centroids, n_init=1)
                labels_gmeans = kmeans.fit_predict(X_scaled)
                centroids = scaler.inverse_transform(kmeans.cluster_centers_)
                node.centroids = centroids
            # 创建子节点
            for i in range(len(centroids)):
                child_indices = labels_gmeans == i
                child_X = X[child_indices]
                child_y = y[child_indices]
                child = Node(child_y)
                node.children.append(child)
                node.children[i].depth = depth + 1
                self._build_tree(child, child_X, child_y, depth + 1)

    @staticmethod
    def _initialize_centroids(X):
        # 使用PCA获取最大主成分方向
        pca = PCA(n_components=1)
        pca.fit(X)
        w = pca.components_[0]
        # 计算投影值并找到中位数
        projections = np.dot(X, w)
        p = np.median(projections)
        # 划分数据
        X1 = X[projections > p]
        X2 = X[projections <= p]
        # 计算初始质心
        c1 = np.mean(X1, axis=0) if len(X1) > 0 else np.zeros(X.shape[1])
        c2 = np.mean(X2, axis=0) if len(X2) > 0 else np.zeros(X.shape[1])
        centroids = np.array([c1, c2])
        return centroids

    def predict(self, X):
        """预测函数"""
        if self.root is None:
            raise Exception("模型尚未训练")
        y_pred = []
        for x in X:
            y_pred.append(self._predict_recursive(self.root, x))
        return np.array(y_pred)

    def _predict_recursive(self, node, x):
        """递归预测"""
        if node.is_leaf:
            return node.predicted_class
        # 计算到所有质心的距离
        distances = [np.linalg.norm(x - c) for c in node.centroids]
        closest_idx = np.argmin(distances)
        # 进入对应子节点
        if closest_idx < len(node.children):
            child = node.children[closest_idx]
            return self._predict_recursive(child, x)
        else:
            # 安全回退：如果没有对应的子节点，返回当前节点的预测值
            return node.predicted_class

    def analyze_structure(self):

        def count_split_nodes(node):
            """统计分裂节点数量"""
            if node.is_leaf is True:
                return 0
            else:
                split_nodes = 1
                for child in node.children:
                    split_nodes += count_split_nodes(child)
                return split_nodes

        def count_leaf_nodes(node):
            """统计叶子节点数量"""
            if node.is_leaf is True:
                return 1
            else:
                leaf_count = 0
                for child in node.children:
                    leaf_count += count_leaf_nodes(child)
                return leaf_count

        def get_depth(node):
            """获取树的深度"""

            if node.is_leaf is True:
                return 0
            else:
                max_depth = 0
                for child in node.children:
                    child_depth = get_depth(child)
                    max_depth = max(max_depth, child_depth)
                return 1 + max_depth

        split_nodes = count_split_nodes(self.root)
        leaf_nodes = count_leaf_nodes(self.root)
        max_depth = get_depth(self.root)

        return {
            'split_nodes': split_nodes,
            'leaf_nodes': leaf_nodes,
            'total_nodes': split_nodes + leaf_nodes,
            'max_depth': max_depth
        }

