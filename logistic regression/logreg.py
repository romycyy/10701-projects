import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


class LogisticRegression(nn.Module):
    def __init__(self, in_dim):
        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(in_dim, 1)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, x) -> torch.Tensor:
        return torch.sigmoid(self.linear(x))
        # TODO: Write the forward function of this model.
        # Hint: You can use `torch.sigmoid()` as the activation function: https://pytorch.org/docs/stable/generated/torch.sigmoid.html


def l2_regularization_penalty(model, lambdaL) -> torch.Tensor:
    """
    Computes the L2 regularization penalty for a given model. Does NOT change the model weights.
    Args:
        model (torch.nn.Module): The model to compute the L2 regularization penalty for.
        lambdaL (float): The L2 regularization strength.
    Returns:
        penalty (torch.Tensor): The L2 regularization penalty for the model.
    """
    # TODO: Implement L2 regularization on model weights.
    # Hint: Use `torch.norm()`: https://pytorch.org/docs/stable/generated/torch.norm.html
    penalty = torch.norm(model.linear.weight, p=2)
    return lambdaL / 2 * torch.pow(penalty, 2)


def compute_metrics(y_true, y_pred):
    """
    Computes the accuracy, precision, recall, and F1-score of a model using predicted and true labels.
    Args:
        y_true (np.array): The true labels of the data.
        y_pred (np.array): The predicted labels of the data.
    Returns:
        accuracy, precision, recall, f1_score, support (floats): Various metric scores for the model.
    """
    # TODO: Convert the predicted and true values into 0 and 1 labels based on a threshold of 0.5 and convert to integer type
    y_true = y_true.astype(int)
    y_pred = (y_pred > 0.5).astype(int)

    # `precision_recall_fscore_support` and `accuracy_score` are functions from the `sklearn` library
    # Reference: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html
    accuracy = accuracy_score(y_true, y_pred)

    # Reference: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html
    precision, recall, f1_score, support = precision_recall_fscore_support(
        y_true, y_pred
    )
    return accuracy, precision, recall, f1_score, support
