import torch # core func
import torch.nn as nn # build neural network
import torch.optim as optim # tools for training those nn
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device}")

"""
Check device
print(inputTensor.device)
print(next(model.parameters()).device)
"""

def learnTensor():
    np_array = np.array([1,2,3])
    tensor_from_numpy = torch.from_numpy(np_array)
    distance = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32, device=device)
    # dtype: int64 default, float32 for float()
    
    print(distance)
    distance = distance.unsqueeze(0) # add empty dim at index 0
    #distance.reshape(6,7)
    distance.transpose(0,1)
    print(distance.shape) # batch size, sample size
    # broadcasting: (1,3) + (1) => (1,3) + (1,3)

def main():
    distance = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32, device=device)
    times = 7 * distance
    
    model = nn.Sequential(
        nn.Linear(1,3),
        nn.ReLU(),
        nn.Linear(3,1),
    ).to(device)
    # define loss func and optimizer
    loss_func = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    adam_optimizer = optim.Adam(model.parameters, lr = 0.001)

    # training
    for epoch in range(1000): # epoch = complete pass through entire dataset
        # reset optimizer
        optimizer.zero_grad()
        # make prediction
        outputs = model(distance)
        # compute loss
        loss = loss_func(outputs, times)
        # calculate adjustment
        loss.backward()
        if (epoch % 100 == 0):
            print(f"Epoch {epoch}: Loss {loss.item()}")
        # update the model
        optimizer.step()
        #layer = model[0] 
        #layer.bias.data.zero_()

    # inference
    with torch.no_grad():
        test_distance = torch.tensor([[67]], dtype=torch.float32, device=device)
        pred_time = model(test_distance)
        print(f"Predicted time for delivery distance of {test_distance} is {pred_time}")

        # inspect the model
        layer = model[0]
        weights = layer.weight.data.cpu().numpy() # have to move to cpu() for IO
        bias = layer.bias.data.cpu().numpy()
        print(f"Weights {weights}. Bias {bias}")

if __name__ == "__main__":
    # main()
    learnTensor()