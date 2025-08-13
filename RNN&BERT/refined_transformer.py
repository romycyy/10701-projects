import math
import tqdm
import time
import torch
import random
import numpy as np
from torch import nn, optim
import pickle

from reference_data_4 import get_dataloader

torch.manual_seed(10701)
random.seed(10701)
np.random.seed(10701)

# Set device based on GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


### DO NOT CHANGE ###
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim, padding_idx=0):
        super().__init__()
        self.table_shape = (vocab_size, embed_dim)
        self.table = torch.randn(self.table_shape, requires_grad=True)

    def forward(self, word_indices):
        return self.table[word_indices]


### DO NOT CHANGE ###
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()
        # Same size as input matrix (for element-wise addition with input matrix)
        self.encoding = torch.zeros(max_len, d_model, requires_grad=False).to(device)

        pos = torch.arange(0, max_len)
        pos = pos.float().unsqueeze(dim=1)

        _2i = torch.arange(0, d_model, step=2).float()

        self.encoding[:, 0::2] = torch.sin(pos / (10000 ** (_2i / d_model)))
        self.encoding[:, 1::2] = torch.cos(pos / (10000 ** (_2i / d_model)))
        # Compute positional encoding to incorporate the positional information of words

    def forward(self, x):
        seq_len = x.shape[1]
        return self.encoding[:seq_len, :]


### DO NOT CHANGE ###
class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=500, drop_prob=0.1):
        super(TransformerEmbedding, self).__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = PositionalEncoding(d_model, max_len)
        self.drop_out = nn.Dropout(p=drop_prob)

    def forward(self, x):
        tok_emb = self.tok_emb(x)
        pos_emb = self.pos_emb(x)
        return self.drop_out(tok_emb + pos_emb)


class AttentionLayer(nn.Module):
    def __init__(self, d_model, d_k, d_v):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v

        # TODO: Initialize, query (W_q), key (W_k), value (W_v) weight matrices and softmax layer
        self.W_q = nn.Linear(d_model, d_k)
        self.W_k = nn.Linear(d_model, d_k)
        self.W_v = nn.Linear(d_model, d_v)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, inp_q, inp_k, inp_v, mask=None):
        # TODO: Implement forward
        q = self.W_q(inp_q)
        k = self.W_k(inp_k)
        v = self.W_v(inp_v)
        # Scores = QK^T / sqrt(d_k)
        # Scores: (batch_size, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        scores = self.softmax(scores)
        z = torch.matmul(scores, v)
        return z


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, d_model, d_k, d_v):
        super().__init__()
        # TODO: Initialize n_heads of AttentionLayer and linear layer
        self.n_heads = n_heads
        self.attention_layers = nn.ModuleList(
            [AttentionLayer(d_model, d_k, d_v) for _ in range(n_heads)]
        )
        self.linear = nn.Linear(n_heads * d_v, d_model)
        # Hint: nn.ModuleList()

    def forward(self, inp_q, inp_k, inp_v, mask=None):
        # TODO: Implement forward
        z = [
            self.attention_layers[i](inp_q, inp_k, inp_v, mask)
            for i in range(self.n_heads)
        ]
        z = torch.cat(z, dim=-1)
        z = self.linear(z)
        return z


class Residual(nn.Module):
    def __init__(self, module, d_model, drop_p=0.1):
        super().__init__()
        self.module = module
        self.gelu = nn.GELU()  # Use GELU activation
        self.dropout = nn.Dropout(drop_p)

    def forward(self, *inp):
        # Apply GELU activation before the module
        x = self.gelu(inp[0])
        x = self.module(*((x,) + inp[1:]))
        return inp[0] + self.dropout(x)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_lin):
        super().__init__()

        # TODO: Initialize feed forward network with ReLU activation
        self.linear1 = nn.Linear(d_model, d_lin)
        self.linear2 = nn.Linear(d_model, d_lin)
        self.linear3 = nn.Linear(d_lin, d_model)
        self.sigmoid = nn.Sigmoid()

    def forward(self, inp):
        # Apply SwiGLU: (Linear1(x) * Sigmoid(Linear2(x))) -> Linear3
        x = self.linear1(inp) * self.sigmoid(self.linear2(inp))
        x = self.linear3(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, n_heads, d_model, d_k, d_v, d_lin):
        super().__init__()
        # TODO: Initialize MultiHeadAttention and FeedForward modules with Residual layers for both
        self.multihead_attention = MultiHeadAttention(n_heads, d_model, d_k, d_v)
        self.feedforward = FeedForward(d_model, d_lin)
        self.residual1 = Residual(self.multihead_attention, d_model)
        self.residual2 = Residual(self.feedforward, d_model)

    def forward(self, inp):
        # TODO: Implement forward
        x = self.residual1(inp, inp, inp)
        x = self.residual2(x)
        return x


class Encoder(nn.Module):
    def __init__(self, n_heads, d_model, d_k, d_v, d_lin, n_layers, vocab_size):
        super().__init__()
        # TODO: Initialize TransformerEmbedding and n_layers of EncoderLayer
        # Hint: nn.ModuleList()
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(n_heads, d_model, d_k, d_v, d_lin) for _ in range(n_layers)]
        )

    def forward(self, inp):
        # TODO: Implement forward by embedding the input and passing it through all layers
        x = self.embedding(inp)
        for layer in self.encoder_layers:
            x = layer(x)
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        n_classes,
        n_heads,
        d_model,
        d_k,
        d_v,
        d_lin,
        n_layers,
    ):
        super().__init__()
        # TODO: Initialize Encoder and Classifier of Transformer model
        self.encoder = Encoder(n_heads, d_model, d_k, d_v, d_lin, n_layers, vocab_size)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, inp):
        # TODO: Implement forward
        # Hint: Return the probability that the input sequence expresses positive sentiment
        # Hint: What should the input to the classifier be?
        x = self.encoder(inp)
        x = self.classifier(x[:, 0, :])
        return x


# Feel free to reuse your RNN training loop!
def train(model, train_loader, epoch, optimizer, criterion):
    train_avg_loss = 0
    num_correct = 0

    # TODO: Set model to training mode
    model.train()

    batch_bar = tqdm.tqdm(
        total=len(train_loader),
        dynamic_ncols=True,
        leave=False,
        position=0,
        desc=f"Train epoch {epoch}",
    )
    for text, label in train_loader:
        # TODO: Move data to device
        text = text.to(device)
        label = label.to(device)

        # TODO: Get model prediction and calculate loss
        pred = model(text)
        loss = criterion(pred, label)
        train_avg_loss += loss
        # TODO: Calculate number of correct predictions
        num_correct += (pred.argmax(dim=-1) == label).sum().item()

        # TODO: Backward pass, update weights, and zero gradients
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        batch_bar.set_postfix(loss="{:.06f}".format(loss))
        batch_bar.update()

    train_avg_loss /= len(train_loader)
    train_accuracy = num_correct / len(train_loader.dataset)
    print(f"Train loss: {train_avg_loss.item()} | Accuracy: {train_accuracy}")
    return train_avg_loss.item(), train_accuracy


def test(model, test_loader, epoch, criterion):
    test_avg_loss = 0
    num_correct = 0

    # TODO: Set model to eval mode
    model.eval()

    batch_bar = tqdm.tqdm(
        total=len(test_loader),
        dynamic_ncols=True,
        leave=False,
        position=0,
        desc=f"Validate epoch {epoch}",
    )
    for text, label in test_loader:
        # TODO: Move data to device
        text = text.to(device)
        label = label.to(device)

        # TODO: Get model prediction and calculate loss
        pred = model(text)
        loss = criterion(pred, label)
        test_avg_loss += loss

        # TODO: Calculate number of correct predictions
        num_correct += (pred.argmax(dim=-1) == label).sum().item()

        batch_bar.set_postfix(loss="{:.06f}".format(loss))
        batch_bar.update()

    test_avg_loss /= len(test_loader)
    test_accuracy = num_correct / len(test_loader.dataset)
    print(f"Test loss: {test_avg_loss.item()} | Accuracy: {test_accuracy}")
    return test_avg_loss.item(), test_accuracy


def run(num_epochs, model, train_loader, test_loader, optimizer, criterion):
    train_loss_hist, train_acc_hist, test_loss_hist, test_acc_hist = [], [], [], []
    for epoch in range(num_epochs):
        print(f"Epoch {epoch}")
        # TODO: Train the model
        train_loss, train_acc = train(model, train_loader, epoch, optimizer, criterion)

        # TODO: Test the model
        test_loss, test_acc = test(model, test_loader, epoch, criterion)

        train_loss_hist.append(train_loss)
        train_acc_hist.append(train_acc)
        test_loss_hist.append(test_loss)
        test_acc_hist.append(test_acc)
    return train_loss_hist, train_acc_hist, test_loss_hist, test_acc_hist


def test_autograder(model, test_loader):
    model.eval()
    predicted_labels_list = []
    with torch.no_grad():
        # Iterate through the test_loader to get the text and labels
        for text, _ in test_loader:
            text = text.to(device)
            prediction = model(text)
            binary_prediction = prediction.argmax(dim=1)
            # Add (text, prediction) pairs to the list
            for pred in binary_prediction:
                predicted_labels_list.append(pred.item())

    # Save the collected data into a pickle file
    with open("predicted_labels.pkl", "wb") as f:
        pickle.dump(predicted_labels_list, f)

    return predicted_labels_list


def main(
    # Hyperparameters
    vocabulary_size=20000,
    batch_size=128,
    max_review_length=50,
    lr=1e-3,
    num_epochs=10,
    n_classes=2,
    n_heads=3,
    d_model=128,
    d_k=32,
    d_v=32,
    d_lin=64,
    n_layers=4,
):

    # TODO: Initialize Transformer model, criterion and optimizer
    model = Transformer(
        vocabulary_size, n_classes, n_heads, d_model, d_k, d_v, d_lin, n_layers
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.to(device)

    # Calculate total and trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters: {total_params}")
    print(f"Trainable Parameters: {trainable_params}")

    train_dataloader, test_dataloader, autograder_dataloader, vocabulary = (
        get_dataloader(vocabulary_size, max_review_length, batch_size)
    )

    # TODO: Train and test the model
    train_loss_list, train_acc_list, test_loss_list, test_acc_list = run(
        num_epochs, model, train_dataloader, test_dataloader, optimizer, criterion
    )
    print(f"Train loss: {train_loss_list} | Accuracy: {train_acc_list}")
    print(f"Test loss: {test_loss_list} | Accuracy: {test_acc_list}")
    test_autograder(model, autograder_dataloader)
    return train_loss_list, test_loss_list


if __name__ == "__main__":
    main()
