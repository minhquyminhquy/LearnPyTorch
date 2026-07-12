# CNN

```python
conv_layer = nn.Conv2d(
    in_channels = 3,
    out_channels = 16, # num of channels
    kernel_size = 3,
    stride = 1, # step size
    padding = 1
) # output feature map

class SimpleCNN(nn.Module):
    def __init__(self): # define architecture
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(...)
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2) # idea: filter already extract important filter -> compress

        self.flatten = nn.Flaten()
        self.fc = nn.Linear( )
        
        # better soution
        self.block1 = nn.Sequential(
            nn.Conv2d(),
            nn.ReLU(), ...
        )
    def forward(self, x): # define dynamic flow
        x = self.block1(x)
```

# Dynamic graph

Serial computation
nn.Sequential = static graph

```python
def forward(self, x):
    if self.flower(x):
        return self.flower_layer(x)
```

# Modular Architectures
```python

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.block = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
    def forward(self, x):
        return self.block(x)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
            
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 10))
        def forward(self, x): # define dynamic flow
            x = self.block1(x)  

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
```

# Workflow
Start explicit -> Look for pattern -> refactor

# Model inspection and debugging