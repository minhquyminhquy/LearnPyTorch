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

4. Training: Measure, diagnose, adjust
GCP -> train

5. Evaluation: Testing, debugging
test set, validate with ROS bag

6. Deployment: Monitor, serving
.pt -> onxx -> tensorRT -> jetson

# Activation function

# Overview of ML Pippeline in Pytorch