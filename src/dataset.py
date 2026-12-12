from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image

class GTSRBDataset(Dataset):
    def __init__(self, df, transform = None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["path"]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = int(row["label"])
        return (img, label)


class CachedGTSRBDataset(Dataset):
    def __init__(self, df, transform = None, resize = 32):
        self.transform = transform
        self.pil_images = []
        self.labels = []
        t = transforms.Resize((resize, resize))
        for i in range(len(df)):
            row = df.iloc[i]
            image = Image.open(row["path"]).convert("RGB")
            image = t(image)
            self.pil_images.append(image)
            self.labels.append(row["label"])

    def __len__(self):
        return len(self.pil_images)

    def __getitem__(self, idx):
        image = self.pil_images[idx]
        if self.transform is not None:
            image = self.transform(image)
        return (image, self.labels[idx])

