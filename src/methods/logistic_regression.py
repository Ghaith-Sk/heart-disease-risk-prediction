import numpy as np

from ..utils import get_n_classes, label_to_onehot, onehot_to_label, append_bias_term


class LogisticRegression(object):
    """
    Logistic regression classifier.
    """

    def __init__(self, lr, max_iters=500):
        """
        Initialize the new object (see dummy_methods.py)
        and set its arguments.

        Arguments:
            lr (float): learning rate of the gradient descent
            max_iters (int): maximum number of iterations
        """
        self.lr = lr
        self.max_iters = max_iters

    def softmax(self, scores):
        # Numerically stable softmax
        exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def fit(self, training_data, training_labels):
        """
        Trains the model, returns predicted labels for training data.

        Arguments:
            training_data (array): training data of shape (N,D)
            training_labels (array): regression target of shape (N,)
        Returns:
            pred_labels (array): target of shape (N,)
        """
        N, D = training_data.shape
        self.C = get_n_classes(training_labels)
        Y = label_to_onehot(training_labels, self.C)
        
        # Initialize weights
        self.weights = np.zeros((D, self.C))
        
        # Gradient descent
        for _ in range(self.max_iters):
            scores = np.dot(training_data, self.weights)
            probs = self.softmax(scores)
            grad = np.dot(training_data.T, (probs - Y)) / N
            self.weights -= self.lr * grad
            
        return self.predict(training_data)

    def predict(self, test_data):
        """
        Runs prediction on the test data.

        Arguments:
            test_data (array): test data of shape (N,D)
        Returns:
            pred_labels (array): labels of shape (N,)
        """
        scores = np.dot(test_data, self.weights)
        return np.argmax(scores, axis=1)