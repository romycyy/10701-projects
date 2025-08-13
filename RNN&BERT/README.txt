Add these 3 files to the same folder as your transformer.py:
"modified_yelp_test2_dataset.pkl", "word_dict.pkl", "reference_data_4.py"

Next, edit "transformer.py" as such: 

1. import pickle

2. Replace “from reference_data import get_dataloader” 
with “from reference_data_4 import get_dataloader”

3. Note that now the dataloader returns 4 things (in this order): 

train_dataloader, test_dataloader, autograder_dataloader, vocab 
= get_dataloader(<original arguments>)

4. Add this function: 

def test_autograder(model, test_loader):
    model.eval()
    predicted_labels_list = []
    with torch.no_grad():
        # Iterate through the test_loader to get the text and labels
        for text, _ in test_loader:
            text = text.to(device)
            prediction = model(text)
            binary_prediction = prediction.argmax(dim=1)
            #Add (text, prediction) pairs to the list
            for pred in binary_prediction:
                predicted_labels_list.append(pred.item())
        
    # Save the collected data into a pickle file
    with open("predicted_labels.pkl", 'wb') as f:
        pickle.dump(predicted_labels_list, f)

    return predicted_labels_list

5. Add this line to the main function after getting autograder_dataloader:

test_autograder(model, autograder_dataloader)

6. Submit "predicted_labels.pkl" to Gradescope Homework 4 Programming (4.4 predicted_labels.pkl)


