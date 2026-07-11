# Data access: Access problem
```python
def download_dataset():
    image_url = ""
    labels_url = ""

    os.makedirs("flower_data", exist_ok=True)
# build a dataset class
class OxfordFlowersDataset(Dataset):
    def __init__(self, root_dir):
        # setup: where to find 
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, 'jpg') # store the path, lazy loading
        labels_mat = scipy.io.loadmat(os.path.join(root_dir, 'imagelabels.mat'))
        self.labels = labels_mat['labels'][0] - 1 # how to start from 0
    def __len__(self):
        # hjow many total sample?
        return len(self.labels)

    def __get_item__(self, index):
        # how to get image and label at index
        # this will be called many time in training
        img_name = f"image_{idx:05d}.jpg"
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path)
        label = self.labels[idx]

        return image, label
```

# Transform pipeline: Quality problem
different size, data have to be in tensor type

```python
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(std= , mean=)
])

img, _ = dataset[0]
resized = transforms.Resize(256)(img) # smoke test here

img_tensor = transforms.ToTensor()(img)
```


# DataLoader
Validation: check performance in training -> test is the final
```python
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True) # shuffle the batch, not data order

for epoch in range(epoch_nums):
    for images,labels in train_loader 
```

# Bugproof Pipelines
Data Augmentation: Angle, lighting, ...

PyTorch supports on the fly augmetnation
```python
transform = transforms.Compose([
    # Random augmentation
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2)
])

# no random augmentaion in validation and test

# tracking errors
def __getitem__(self, idx):
    try:
        ...
    except Exception as e:
        self.error_log.append({
            'index': idx,
            'error': str(e),
            'path': img_path if 'img_path' in locals() else 'unknown'
        })

        print(f"Waring at etc")
        next_idx = (idx + 1) % len(self)
        return self.__getitem__(next_idx)

```