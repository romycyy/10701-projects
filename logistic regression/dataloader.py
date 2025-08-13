import pickle
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset


## Define the dataset class
class miniYelpReviewsDataset(Dataset):
    """Subset of the Yelp Reviews dataset."""

    def __init__(self, data_dictionary, split):
        """
        Args:
            split (string): Either 'train', 'val', or 'test'.
        """
        # TODO: Fill in the data fields of the class
        # Hint: We printed the keys of `data_dictionary` earlier
        # Tip: Only get the data for the split we want
        self.sentence_embeddings = data_dictionary[split + "_embeddings"]
        self.text_list = data_dictionary[split + "_text"]
        self.label_list = data_dictionary[split + "_label"]
        self._dataset_size = len(self.text_list)

    def __len__(self) -> int:
        # TODO: Fill in this method
        return self._dataset_size

    def __getitem__(self, idx) -> dict:
        if torch.is_tensor(idx):
            idx = idx.tolist()

        text = self.text_list[
            idx
        ]  # not needed for training, but can be useful if you want to do qualitative analysis.
        features = self.sentence_embeddings[idx].astype(np.float32)
        label = np.array([self.label_list[idx]]).astype(np.float32)

        # TODO: Create the sample, which is a dictionary of text, features, and labels
        sample = {"text": text, "features": features, "label": label}

        return sample


if __name__ == "__main__":
    data_dictionary = pickle.load(open("miniYelpReviewsDataset_dictionary.pkl", "rb"))

    # Create the Dataset, then pass into the Dataloader
    train_set = miniYelpReviewsDataset(data_dictionary, split="train")
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

    # Here we are simply checking one batch from the train_loader.
    for b_idx, sample in enumerate(train_loader):
        print(b_idx)
        print(sample.keys())
        print(sample["text"].__len__())
        print(sample["text"][0])
        print(sample["features"].shape)
        print(sample["label"].shape)
        break
