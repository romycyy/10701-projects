# Import necessary packages
import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers.utils import logging
from tqdm import tqdm
import pickle

from dataloader import miniYelpReviewsDataset
from logreg import LogisticRegression, l2_regularization_penalty, compute_metrics

logging.set_verbosity_error()  # Suppress warning messages


torch.manual_seed(10701)
random.seed(10701)
np.random.seed(10701)


# Set the device you will run your experiments in. Try to use a GPU ('cuda') to speed up the experiments.
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print("Device: ", DEVICE)


def main(
    data_dictionary,
    lr=0.001,
    momentum_sgd=0,
    batch_size=32,
    lambdaL=0,
    num_epochs=1,
    shuffle_train=False,
):
    # TODO: Instantiate the following objects:
    # The Logistic Regression model using the class defined earlier; don't forget to pass the model to DEVICE!
    # A binary cross-entroy loss function, used for binary classification tasks
    # An SGD optimizer with the learning rate and momentum defined earlier
    model = LogisticRegression(in_dim=data_dictionary["train_embeddings"].shape[1])
    model = model.to(DEVICE)  # Pass the model to DEVICE (CPU or GPU)
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum_sgd)

    # Print the model
    print(model)

    # TODO: Create train, validation, and test sets using our custom Dataset class
    train_set = miniYelpReviewsDataset(data_dictionary, split="train")
    val_set = miniYelpReviewsDataset(data_dictionary, split="val")
    test_set = miniYelpReviewsDataset(data_dictionary, split="test")

    # TODO: Create Dataloaders for each dataset; set `shuffle=True` for the train loader only, and false for validation and test loaders
    # IMPORTANT: set shuffle=shuffle_train for the train_loader, we expect your code to follow this for autograding
    # set shuffle_train=True/False to actually change the whether to shuffle
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=shuffle_train)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # Let's see the number of mini-batches in each of them.
    print(len(train_loader), len(val_loader), len(test_loader))

    # Train the model
    train_loss, val_loss = train(
        model, train_loader, val_loader, criterion, lambdaL, optimizer, num_epochs
    )

    # print weights and bias for comparsion
    print("weights", model.linear.weight)
    print("bias", model.linear.bias)

    # Test the model
    accuracy, precision, recall, f1, avg_loss = test(
        model, test_loader, criterion, lambdaL
    )

    return train_loss, val_loss, accuracy, precision, recall, f1, avg_loss


def single_epoch(split, model, loader, criterion, lambdaL, optimizer=None):
    """
    Perform a single epoch of training or validation.
    Args:
        split (string): A string specifying whether the function is used for training, validation, or testing.
        model (torch.nn.Module): The model to train or evaluate.
        loader (torch.utils.data.DataLoader): The dataloader of the data to train or evaluate on.
        criterion (torch.nn.modules.loss._Loss): The loss function to use for training.
        lambdaL (float): The L2 regularization strength.
        optimizer (torch.optim.Optimizer, optional): The optimizer to use for training.
    Returns:
        accuracy, precision, recall, f1_score, support (floats): Various metric scores for the model.
    """
    if split == "train":
        model.train()
        assert optimizer is not None, "An optimizer is needed for training."
    else:
        model.eval()

    y_true = []
    y_pred = []
    avg_loss = []
    for batch_idx, sample in enumerate(loader):

        # TODO: Get features and labels from the sample and send to device
        # Hint: Refer to the function `train_loop` from Recitation 2
        features = sample["features"].to(DEVICE)
        labels = sample["label"].to(DEVICE)

        # TODO: Call the model's forward pass to get predictions
        predictions = model(features)

        # TODO: Calculate loss and apply L2 regularization
        loss = criterion(predictions, labels) + l2_regularization_penalty(model, lambdaL)

        if split == "train":
            # Backward pass and optimization (only for training split)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # TODO: Zero out gradients
            # TODO: Calculate gradients
            # TODO: Perform a single optimization step (parameter update)

        y_true += labels.detach().cpu().view(-1).numpy().tolist()
        y_pred += predictions.detach().cpu().view(-1).numpy().tolist()
        avg_loss += [loss.detach().cpu().item()]

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    avg_loss = np.mean(avg_loss)

    accuracy, precision, recall, f1, support = compute_metrics(y_true, y_pred)

    return y_true, y_pred, accuracy, precision, recall, f1, support, avg_loss


def train(model, train_loader, val_loader, criterion, lambdaL, optimizer, num_epochs):
    eval_every = 1  ## frequency of model evaluation on the validation set
    best_val_acc = -1
    lowest_loss = 1e10

    model_save_dir = "log_reg_model.pth"

    train_acc = []
    val_acc = []

    train_loss = []
    val_loss = []

    VERBOSE = 1  # Set to 2 if you want to print a message every time the validation loss improves

    progress_bar = tqdm(total=num_epochs, position=0, leave=True)

    for epoch in range(num_epochs):
        progress_bar.update(1)
        outputs = single_epoch(
            split="train",
            model=model,
            loader=train_loader,
            criterion=criterion,
            lambdaL=lambdaL,
            optimizer=optimizer,
        )
        train_acc += [outputs[2]]
        train_loss += [outputs[-1]]

        if (epoch + 1) % eval_every == 0:
            with torch.no_grad():
                outputs = single_epoch(
                    split="val",
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    lambdaL=lambdaL,
                )

            _, _, accuracy, precision, recall, f1, support, avg_loss = (
                outputs  ## NOTE: we are returning all metrics' scores here.
            )
            val_acc += [accuracy]
            val_loss += [avg_loss]

            if VERBOSE in {1, 2}:
                progress_bar.set_postfix(
                    {
                        "Epoch": f"[{epoch+1}/{num_epochs}]",
                        "val_loss": round(avg_loss, 3),
                        "val_acc": round(accuracy, 3),
                        "train_acc": round(train_acc[-1], 3),
                    }
                )

            if lowest_loss > avg_loss:
                if VERBOSE in {2}:
                    print(
                        f"\tLowest validation loss improved from {lowest_loss} to {avg_loss}. Saving model at {model_save_dir}"
                    )
                lowest_loss = avg_loss
                best_val_acc = accuracy
                torch.save(model.state_dict(), model_save_dir)

    del progress_bar
    return train_loss, val_loss


def test(model, test_loader, criterion, lambdaL):
    model.load_state_dict(torch.load("log_reg_model.pth", weights_only=True))

    with torch.no_grad():
        outputs = single_epoch(
            split="val",
            model=model,
            loader=test_loader,
            criterion=criterion,
            lambdaL=lambdaL,
        )

        y_true, y_pred, accuracy, precision, recall, f1, support, avg_loss = outputs

    return accuracy, precision, recall, f1, avg_loss


if __name__ == "__main__":
    data_dictionary = pickle.load(open("miniYelpReviewsDataset_dictionary.pkl", "rb"))
    train_loss, val_loss, accuracy, precision, recall, f1, avg_loss = main(
        data_dictionary
    )
    # Graph plots of losses
    plt.figure()
    plt.plot(train_loss, linestyle="-", color="orange", label="Train Loss")
    plt.plot(val_loss, linestyle="-", color="green", label="Val Loss")

    plt.title("Training and validation Loss Curves")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)
    plt.savefig("pytorch_losses.png")

    print(f"Test scores:")
    print(f"\t accuracy: \t{accuracy:.4f}")
    print(f"\t precision: \t{precision.mean():.4f}")
    print(f"\t recall: \t{recall.mean():.4f}")
    print(f"\t f1-score: \t{f1.mean():.4f}")
    print(f"\t avg_loss: \t{avg_loss:.4f}")
