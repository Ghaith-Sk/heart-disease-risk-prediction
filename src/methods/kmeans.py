import numpy as np
import itertools
from src.utils import accuracy_fn, macrof1_fn 

class KMeans(object):
    """
    kNN classifier object.
    """

    def __init__(self, max_iters=500):
        """
        Call set_arguments function of this class.
        """
        self.max_iters = max_iters
        self.centroids = None
        self.best_permutation = None
   
    
    def compute_distance(self, data, centers):
        """
        Compute the euclidean distance between each datapoint and each center.
       
        Arguments:    
            data: array of shape (N, D) where N is the number of data points, D is the number of features (:=pixels).
            centers: array of shape (K, D), centers of the K clusters.
        Returns:
            distances: array of shape (N, K) with the distances between the N points and the K clusters.
        """
        N = data.shape[0]
        K = centers.shape[0]
   
        distances = np.zeros((N, K))
        for k in range(K):
            center = centers[k]
            distances[:, k] = np.sqrt(((data - center) ** 2).sum(axis=1))
        return distances
    
    def assign_data(self,training_data):
        """
        Performs K-Means clustering on the given training data.

        This method initializes cluster centers randomly, then iteratively updates
        the cluster assignments and centers until convergence or a maximum number
        of iterations is reached.

        Assumes the number of clusters is fixed at 5.

        Args:
            training_data (np.ndarray): The data to cluster, of shape (N, D),
            where N is the number of samples and D is the dimensionality.

        Returns:
            centers (np.ndarray): The final cluster centers, of shape (5, D).
            cluster_assignments (np.ndarray): An array of shape (N,) where each 
            entry is the index (0 to 4) of the cluster assigned to the corresponding 
            data point.
        """
        indexes = np.random.permutation(training_data.shape[0])[:5]
        centers = training_data[indexes]
        for i in range (self.max_iters) : 
            distances = self.compute_distance(training_data,centers)
            cluster_assignments = np.argmin(distances, axis=1)
            new_centers = np.array([training_data[cluster_assignments == k].mean(axis=0) for k in range(5)])
            if np.all(new_centers == centers):
                break
            centers = new_centers
        return centers,cluster_assignments
        
    def fit(self, training_data, training_labels):
        """
        Trains the model, returns predicted labels for training data.
        Hint:
            (1) Since Kmeans is unsupervised clustering, we don't need the labels for training. But you may want to use it to determine the number of clusters.
            (2) Kmeans is sensitive to initialization. You can try multiple random initializations when using this classifier.

        Arguments:
            training_data (np.array): training data of shape (N,D)
            training_labels (np.array): labels of shape (N,).
        Returns:
            pred_labels (np.array): labels of shape (N,)
        """
        K = len(np.unique(training_labels))
        
        best_accuracy = 0
        best_macrof1 = 0
        for _ in range(20):
            centers,assignments= self.assign_data(training_data)  
            cluster_center_label = np.zeros(centers.shape[0])
            for k in range(centers.shape[0]):
                indices = np.where(assignments == k)[0]
                if len(indices)==0 :
                    cluster_center_label[k] = -1
                    continue

                labels_in_cluster = training_labels[indices]
                unique_labels, counts = np.unique(labels_in_cluster, return_counts=True)

                majority_label = unique_labels[np.argmax(counts)]
                cluster_center_label[k] = majority_label

            accuracy = accuracy_fn(assignments,training_labels)
            macrof1 = macrof1_fn(assignments, training_labels)
            if accuracy > best_accuracy and macrof1 > best_macrof1:
                best_accuracy = accuracy
                best_macrof1 = macrof1
                pred_labels = cluster_center_label[assignments]
                self.best_permutation= cluster_center_label
                self.centroids = centers

        return pred_labels



    def predict(self, test_data):
        """
        Runs prediction on the test data.

        Arguments:
            test_data (np.array): test data of shape (N,D)
        Returns:
            test_labels (np.array): labels of shape (N,)
        """
        distances = self.compute_distance(test_data,self.centroids)
        cluster_assignments = np.argmin(distances, axis=1)
        test_labels = self.best_permutation[cluster_assignments]
        return test_labels



    