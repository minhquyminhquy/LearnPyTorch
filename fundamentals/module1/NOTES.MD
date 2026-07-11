# ML Pipeline
1. Data ingestion: Raw data collection
- Split into batches
(public dataset, ROS bags, etc)

2. Data prep: Access, Quality, Efficiency
```python
- transform, Dataset, DataLoader

transform = transforms.Compose([
    transforms.toTensor()
    transforms.Normalize((mean,), (std, ))
])
# next wrap in dataset obj
dataset = SomeDataset('./data', train=True, download=True, transform=transform)
# load in batches
dataset_loader = DataLoader(dataset, batch_size=32, shuffle=True)
# training
for batch_index, (data, labels) in enumerate(dataset_loader):
    output = model(data)

```
(outliers?)

3. Modeling: Model building
(architecture, loss func, etc)
```python
class ExampleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(6, 60) # class onwing sub obj
        self.relu = nn.ReLU()
        self.layer_2 = nn.Linear(60, 1)

    def forward(self, x):
        x = self.layer_1(x)
        x = self.relu(x) 
        x = self.layer_2(x)
        return x

# if want inference, use model(data), not forward(data)
```

4. Training: Measure, diagnose, adjust
GCP -> train

```python
loss = loss_func(y_pred, y_truth)
loss.backward() # diagnose here
optimizer.step() # update
```

5. Evaluation: Testing, debugging
test set, validate with ROS bag

```python
model.eval() # switch model to eval mode
with torch.no_grad(): # disable gradient tracking
    ...
```

6. Deployment: Monitor, serving
.pt -> onxx -> tensorRT -> jetson

# Activation function

# Overview of ML Pippeline in Pytorch