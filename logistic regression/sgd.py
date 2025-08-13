import pickle
import torch
import matplotlib.pyplot as plt

torch.manual_seed(10701)


# TODO: implement this function
def sigmoid(x) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))


# TODO: implement this function per batch
def compute_gradient_w(x, y, w, b) -> torch.Tensor:
    temp = sigmoid(torch.matmul(x, w) + b) - y
    ans = torch.mean(temp.view(-1, 1) * x, dim=0)
    return ans


# TODO: implement this function per batch
def compute_gradient_b(x, y, w, b) -> torch.Tensor:
    temp = sigmoid(torch.matmul(x, w) + b) - y
    ans = torch.mean(temp)
    return ans


# TODO: implement this function
def cross_entropy_loss(y, y_pred) -> torch.Tensor:
    a = (y) * torch.log(y_pred)
    b = (1 - y) * torch.log(1 - y_pred)
    ans = (-(a + b)).mean()
    return ans


def optimize(
    train_embeddings,
    train_label,
    val_embeddings,
    val_label,
    epochs=50,
    lr=0.01,
    batch_size=1,
    shuffle=True,
):
    # print(train_embeddings.shape, train_label.shape)
    assert train_embeddings.shape[1] == val_embeddings.shape[1]
    embedding_dim = train_embeddings.shape[1]
    training_size = train_embeddings.shape[0]

    w = torch.zeros(embedding_dim, dtype=torch.float32)  # TODO: initialize the weights to a zero vector
    b = torch.zeros(1, dtype=torch.float32)  # TODO: initialize the bias as 0

    train_losses = []
    val_losses = []

    for epoch in range(0, epochs):
        if shuffle:
            # Shuffle the dataset
            id = torch.randperm(training_size)
            X = train_embeddings[id]  # shuffled embeddings
            y = train_label[id]  # shuffled labels
        else:
            X = train_embeddings  # original embeddings
            y = train_label  # original labels
        # Loop through batches and compute the gradient
        for idx in range(0, train_embeddings.shape[0], batch_size):
            X_batch = X[idx : idx + batch_size]  # get embedding batch from X
            y_batch = y[idx : idx + batch_size]  # get label batch from Y
            # Update the parameters w, b using the gradients from the mini-batch
            gradient_w = compute_gradient_w(X_batch, y_batch, w, b)
            gradient_b = compute_gradient_b(X_batch, y_batch, w, b)
            w -= lr * gradient_w
            b -= lr * gradient_b

        # calculate training and validation loss after each epoch
        temp = (torch.matmul(train_embeddings, w)) + b
        train_out = sigmoid(temp)
        train_loss = cross_entropy_loss(train_label, train_out)

        val_out = sigmoid(torch.matmul(val_embeddings, w) + b)
        val_loss = cross_entropy_loss(val_label, val_out)

        print(f"Epoch {epoch} Training Loss: {train_loss}")
        print(f"Epoch {epoch} Validation Loss: {val_loss}")

        train_losses.append(train_loss)
        val_losses.append(val_loss)

    # print weights and bias for comparsion
    print("weights", w)
    print("bias", b)

    return train_losses, val_losses


if __name__ == "__main__":
    data_dictionary = pickle.load(open("miniYelpReviewsDataset_dictionary.pkl", "rb"))

    # preparing the training, validation, and test datasets
    train_embeddings, train_label = torch.Tensor(
        data_dictionary["train_embeddings"]
    ), torch.Tensor(data_dictionary["train_label"])
    val_embeddings, val_label = torch.Tensor(
        data_dictionary["val_embeddings"]
    ), torch.Tensor(data_dictionary["val_label"])
    test_embeddings, test_label = torch.Tensor(
        data_dictionary["test_embeddings"]
    ), torch.Tensor(data_dictionary["test_label"])

    epochs = 50

    train_losses, val_losses = optimize(
        train_embeddings, train_label, val_embeddings, val_label, epochs=epochs, shuffle=True, lr=0.01, batch_size=1
    )

    # plotting losses
    plt.figure()
    plt.plot(list(range(0, epochs)), train_losses, label="Training Loss")
    plt.plot(list(range(0, epochs)), val_losses, label="Validation Loss")
    plt.legend()
    plt.savefig("manual_losses1.png")