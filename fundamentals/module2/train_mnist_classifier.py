from re import L
import torch
from torch._inductor.config import batch_fusion
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from pathlib import Path

device =  torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Use {device}")

class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        # [64 (batch_size), 28, 28, 1] to [64, 784]
        self.flatten = nn.Flatten() 
        self.layers = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        x = self.layers(x)
        return x

def train_epoch(model, train_loader, loss_function, optimizer, device):
    model.train() # put to train mode
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()

        # track progress
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        # print every 100 batches
        if batch_index % 100 == 0 and batch_index > 0:
            avg_loss = running_loss / 100
            accuracy = correct / total * 100.0
            print(f"    [{batch_index * 64 }/{60000}]"
                f"Loss: {avg_loss:.3f} | Accuracy: {accuracy:.2f}%")
            running_loss = 0.0
    return model, avg_loss

def evaluation(model, test_loader, device):
    model.eval()
    num_correct_predictions = 0
    total_predictions = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            batch_size = targets.size(0)
            total_predictions += batch_size

            _, predicted_indices = outputs.max(1)
            corrected_precisions = predicted_indices.eq(targets)
            num_correct_in_batch = corrected_precisions.sum().item()
            num_correct_predictions += num_correct_in_batch

    accuracy_percentage = (num_correct_predictions / total_predictions) * 100.0
    print(f"\tAccuracy: {accuracy_percentage}%")
    return accuracy_percentage

def main():
    # data pipeline
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.1307,), std=(0.3081,) )
    ])
    # Load MNIST dataset
    train_dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=transform,
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    model = MNISTClassifier().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    num_epochs = 3
    train_loss = []
    test_acc = []
    for epoch in range(num_epochs):
        print(f"[Training] Epoch {epoch+1}")
        trained_model, loss = train_epoch(model, train_loader, loss_function, optimizer, device)
        train_loss.append(loss)
        print(f"[Testing] Epoch {epoch+1}")
        accuracy = evaluation(trained_model, test_loader, device)
        test_acc.append(accuracy)

    # save the model for inference
    save_path = Path(__file__).resolve().parent / "runs" / "mnist_classifier.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": trained_model.state_dict(),
        "test_acc": test_acc,
    }, save_path)
    print(f"Saved trained model to {save_path}")
if __name__ == "__main__":
    main()