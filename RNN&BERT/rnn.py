import math
import tqdm
import string
import time
import random
import numpy as np
import torch
from torch import nn, optim

from reference_data import get_dataloader

# Set device based on GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(10701)
random.seed(10701)
np.random.seed(10701)


class RNN(nn.Module):
    def __init__(self, vocab_size, input_size, hidden_size, output_size, batch_size):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size

        self.embedding = nn.Embedding(vocab_size, self.input_size)

        # RNN layer
        self.wxh = nn.Linear(self.input_size, self.hidden_size)
        self.whh = nn.Linear(self.hidden_size, self.hidden_size)
        self.why = nn.Linear(self.hidden_size, self.output_size)

        # activation function
        self.activation = nn.Tanh()

        # layer normalization
        self.ln = nn.LayerNorm(self.hidden_size)

    def forward(self, input: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        # TODO: Implement forward pass including layer normalization
        embed = self.embedding(input)
        # print(f"embed: {embed.shape}")
        wxh = self.wxh(embed)
        # print(f"wxh: {wxh.shape}")
        whh = self.whh(hidden)
        # print(f"whh: {whh.shape}")
        ln = self.ln(wxh + whh)
        # print(f"ln: {ln.shape}")
        act = self.activation(ln)
        # print(f"act: {act.shape}")
        why = self.why(act)
        # print(f"why: {why.shape}")
        return why, act

    def init_hidden(self) -> torch.Tensor:
        return torch.zeros(self.batch_size, self.hidden_size)


def train(data_loader, model: RNN, criterion, optimizer):
    train_avg_loss = 0
    num_correct = 0

    # TODO: Set model to training mode
    model.train()

    # TODO: Implement training loop
    # Hint: See reference_data.py for the format of data_loader batches
    for text, label in tqdm.tqdm(data_loader, leave=False):
        # TODO: Convert labels to LongTensors and move to device
        label = label.to(device)
        text = text.to(device)

        # TODO: Initialize hidden state
        hidden = model.init_hidden()

        # TODO: Perform forward pass and calculate avg loss over all time steps
        loss = 0
        size = text.shape[1]
        for i in range(size):
            output, hidden = model.forward(text[:, i], hidden)
            current_loss = criterion(output, label)
            loss += current_loss
            train_avg_loss += current_loss.item() / size
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # TODO: Calculate number of correct predictions
        num_correct += (output.argmax(dim=1) == label).sum().item()

    train_avg_loss = train_avg_loss / len(data_loader)
    train_accuracy = num_correct / len(data_loader.dataset)
    print(f"Train loss: {train_avg_loss} | Accuracy: {train_accuracy}")
    return train_avg_loss, train_accuracy

    # Uncomment the line below once the training loop is implemented to print
    # the loss and accuracy at the end of each epoch
    # print(f"Train loss: {test_avg_loss/len(data_loader.dataset)} | Accuracy: {num_correct/len(data_loader.dataset)}")


def test(data_loader, rnn: RNN, criterion):
    test_avg_loss = 0
    num_correct = 0

    # TODO: Set model to eval mode
    rnn.eval()

    # TODO: Implement testing loop
    # Hint: Do we want to update gradients when testing?
    with torch.no_grad():
        for text, label in tqdm.tqdm(data_loader, leave=False):
            label = label.to(device)
            text = text.to(device)

            hidden = rnn.init_hidden()
            size = text.shape[1]
            for i in range(size):
                output, hidden = rnn.forward(text[:, i], hidden)
                loss = criterion(output, label)
                test_avg_loss += loss.item() / size

            num_correct += (output.argmax(dim=1) == label).sum().item()
    test_avg_loss = test_avg_loss / len(data_loader)
    test_accuracy = num_correct / len(data_loader.dataset)
    print(f"Test loss: {test_avg_loss} | Accuracy: {test_accuracy}")
    return test_avg_loss, test_accuracy

    # Uncomment the line below once the training loop is implemented to print
    # the loss and accuracy at the end of each epoch


def run(num_epochs, train_dataloader, test_dataloader, rnn, criterion, optimizer):
    train_loss_list = []
    test_loss_list = []
    for epoch in range(num_epochs):
        print(f"Epoch {epoch}")
        # TODO: Perform one epoch of training and testing
        train_loss, train_acc = train(train_dataloader, rnn, criterion, optimizer)
        test_loss, test_acc = test(test_dataloader, rnn, criterion)
        train_loss_list.append(train_loss)
        test_loss_list.append(test_loss)
    print(f"Train loss: {train_loss_list} | Test loss: {test_loss_list}")
    return train_loss_list, test_loss_list


def main(
    # Hyperparameters
    vocabulary_size=20000,
    batch_size=128,
    input_size=64,
    hidden_size=128,
    max_review_length=50,
    lr=1e-4,
    num_epochs=10,
    num_classes=2,
):

    train_dataloader, test_dataloader, full_vocab = get_dataloader(
        vocabulary_size, max_review_length, batch_size
    )

    # TODO: Initialize model
    rnn = RNN(vocabulary_size, input_size, hidden_size, num_classes, batch_size)

    # TODO: Initialize loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(rnn.parameters(), lr=lr)

    # TODO: Run training and testing
    train_loss_list, test_loss_list = run(
        num_epochs, train_dataloader, test_dataloader, rnn, criterion, optimizer
    )

    # total_params = sum(p.numel() for p in rnn.parameters())
    # print(f"Total parameters: {total_params}")
    print(f"Train loss: {train_loss_list} | Test loss: {test_loss_list}")

    return train_loss_list, test_loss_list


if __name__ == "__main__":
    main()
