import os
import numpy as np
import cv2
import torch
from torchvision import transforms
import pandas as pd
import torchvision
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
import kornia.augmentation
import copy

class DenoiseGPU(object):
    def __init__(self, device):
        self.device = device

    def __call__(self, img):
        img_tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(self.device)
        img_tensor = img_tensor / 255.0
        filtered = kornia.filters.bilateral_blur(img_tensor, kernel_size=(5, 5), sigma_color=6.0, sigma_space=(20.0, 20.0))
        result = (filtered * 255.0).squeeze().cpu().numpy()
        return result.astype('uint8')

        
class CLAHETransformGPU(object):
    def __init__(self, device):
        self.device = device

    def __call__(self, img):
        img_tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(self.device)
        img_tensor = img_tensor / 255.0
        clahe_result = kornia.enhance.equalize_clahe(
            img_tensor,
            clip_limit=1.5,
            grid_size=(8, 8)
        )
        result = clahe_result.squeeze()
        result = (result - result.min()) / (result.max() - result.min()) * 255
        return result.cpu().numpy().astype("uint8")


class CustomSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, collate_fn):
        self.dataset = dataset
        self.indices = indices
        self.collate_fn = collate_fn
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]
    

class QuadrantSplitGPU(object):
    def __init__(self, device):
        self.device = device

    def __call__(self, img):
        if isinstance(img, np.ndarray):
            img_tensor = torch.from_numpy(img).to(self.device)
        else:
            img_tensor = img.to(self.device)
            
        height, width = img_tensor.shape
        half_width, half_height = width // 2, height // 2
            
        top_left = img_tensor[:half_height, :half_width]
        top_right = img_tensor[:half_height, half_width:]
        bottom_left = img_tensor[half_height:, :half_width]
        bottom_right = img_tensor[half_height:, half_width:]
        
        return [
            top_left.cpu().numpy(),
            top_right.cpu().numpy(),
            bottom_left.cpu().numpy(),
            bottom_right.cpu().numpy()
        ]


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file ,root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_info = []
        self.df = pd.read_csv(csv_file)

        for _, row in self.df.iterrows():
            path = row['image']
            label = row['target']
            self.image_info.append(
                {
                    'path': os.path.join(self.root_dir, path),
                    'label': label
                }
            )
    
    def __len__(self):
        return len(self.image_info)
    
    def __getitem__(self, index):
        image_info = self.image_info[index]
        image = cv2.imread(image_info['path'], cv2.IMREAD_GRAYSCALE)
        label = image_info['label']
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)
            

class EnsembleModel(torch.nn.Module):
    def __init__(self, resnet_model, vgg_model):
        super(EnsembleModel, self).__init__()
        self.num_classes = 2
        self.resnet_model = resnet_model
        self.vgg_model    = vgg_model

        for param in self.resnet_model.parameters():
            param.requires_grad = False
        for param in self.vgg_model.parameters():
            param.requires_grad = False

        self.fc = torch.nn.Sequential(
            torch.nn.Linear(8, 16), 
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(16, self.num_classes)
        )

    def forward(self, x):
        resnet_pred = self.resnet_model(x) 
        vgg_pred = self.vgg_model(x)
        
        combined = torch.cat((resnet_pred, vgg_pred), dim=1)
        output = self.fc(combined)
        return output

device = torch.device("cuda:1")

test_augmentations = torch.nn.Sequential(
    kornia.augmentation.CenterCrop(size=(486, 486)),
    kornia.augmentation.Resize(size=(224, 224))
).to(device)

train_augmentations = torch.nn.Sequential(
        kornia.augmentation.RandomHorizontalFlip(p=0.5), 
        kornia.augmentation.RandomVerticalFlip(p=0.5),    
        kornia.augmentation.RandomRotation(degrees=20),
        kornia.augmentation.RandomCrop(size=(486,486), p=1),
        kornia.augmentation.Resize(size=(224, 224))
).to(device)


def quadrant_collate_train(batch, device):
    all_quadrants = []
    all_labels = []
    for sample, label in batch:
        for quadrant in sample:
            all_quadrants.append(quadrant)
            all_labels.append(label)
    
    tensor_quadrants = torch.stack([torch.from_numpy(q).float() / 255.0 for q in all_quadrants])
    tensor_quadrants = tensor_quadrants.unsqueeze(1).to(device)

    tensor_quadrants = train_augmentations(tensor_quadrants)
    
    mean = torch.tensor([0.485]).to(device)
    std = torch.tensor([0.229]).to(device)
    tensor_quadrants = (tensor_quadrants - mean) / std
    
    tensor_labels = torch.tensor(all_labels, dtype=torch.long).to(device)
    return tensor_quadrants, tensor_labels


def quadrant_collate_test(batch, device):
    all_quadrants = []
    all_labels = []
    for sample, label in batch:
        for quadrant in sample:
            all_quadrants.append(quadrant)
            all_labels.append(label)
    
    tensor_quadrants = torch.stack([torch.from_numpy(q).float() / 255.0 for q in all_quadrants])
    tensor_quadrants = tensor_quadrants.unsqueeze(1).to(device)

    tensor_quadrants = test_augmentations(tensor_quadrants)
    
    mean = torch.tensor([0.485]).to(device)
    std = torch.tensor([0.229]).to(device)
    tensor_quadrants = (tensor_quadrants - mean) / std
    
    tensor_labels = torch.tensor(all_labels, dtype=torch.long).to(device)
    return tensor_quadrants, tensor_labels


def train_model(model, train_loader, val_loader, criterion, optimizer, device, n_epochs):
    early_stop_ctr = 0
    best_val_acc = 0.0
    delta = 0.01
    patience = 6
    best_states = None
    scheduler = ReduceLROnPlateau(
    optimizer, 
    mode='max',  
    factor=0.4,
    patience=3,
    )


    for epoch in range(n_epochs):
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images) 
            _, predicted = torch.max(outputs.data, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        val_loss = 0.0
        total = 0
        correct = 0
        model.eval()

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                total += labels.size(0)
                outputs = model(images) 
                _, predicted = torch.max(outputs.data, 1)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                correct += (predicted==labels).sum().item()
        
        val_acc = correct / total
        scheduler.step(val_acc)
        print(f"EPOCH {epoch+1}/{n_epochs}")
        print(f"Train loss: {train_loss/len(train_loader):.3f}, Val loss: {val_loss/len(val_loader):.3f}, Val accuracy: {val_acc:.3f}")

        if val_acc > best_val_acc + delta:
            best_val_acc = val_acc
            best_states = copy.deepcopy(model.state_dict())
            early_stop_ctr = 0
        elif val_acc > best_val_acc:
            early_stop_ctr += 1
        else:
            early_stop_ctr += 1

        if early_stop_ctr >= patience:
            return best_states
        
    return best_states



transform_pipeline = transforms.Compose([
    DenoiseGPU(device),
    CLAHETransformGPU(device),
    QuadrantSplitGPU(device)
])

full_dataset = ImageDataset(
    csv_file="archive/train.csv",
    root_dir="tmp/Images/dataset_biopsies_small",
    transform=transform_pipeline
)

test_dataset=ImageDataset(
    csv_file="archive/test.csv",
    root_dir="tmp/Images/dataset_biopsies_small",
    transform=transform_pipeline
)

labels = [full_dataset[i][1].item() for i in range(len(full_dataset))]

train_indices, val_indices = train_test_split(
    range(len(full_dataset)),
    test_size=0.3,
    stratify=labels,
    random_state=42
)

train_dataset = CustomSubset(full_dataset, train_indices, quadrant_collate_train)
val_dataset = CustomSubset(full_dataset, val_indices, quadrant_collate_test)

train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=quadrant_collate_train)
val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=quadrant_collate_test)
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=8, shuffle=False, collate_fn=quadrant_collate_test)

loss_fn = torch.nn.CrossEntropyLoss()
resnet18_model = torchvision.models.resnet18(pretrained=True)

original_weights = resnet18_model.conv1.weight.data
grayscale_weights = original_weights.mean(dim=1, keepdim=True)
resnet18_model.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
resnet18_model.conv1.weight.data = grayscale_weights

num_features = resnet18_model.fc.in_features
resnet18_model.fc = torch.nn.Sequential(
    torch.nn.Linear(num_features, 128),
    torch.nn.BatchNorm1d(128),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.5),
    torch.nn.Linear(128, 4)
)

for name, param in resnet18_model.named_parameters():
    if 'fc' not in name:
        param.requires_grad = False
    else:
        param.requires_grad = True
        

resnet18_model = resnet18_model.to(device)
optimizer_resnet = torch.optim.SGD(
    filter(lambda p: p.requires_grad, resnet18_model.parameters()),
    lr=0.0003,
    momentum=0.9,
    weight_decay=0.02
)

print("\nTRENIRANJE RESNET18 MODELA:")
trained_model_states = train_model(model=resnet18_model, 
            train_loader=train_dataloader, 
            val_loader=val_dataloader, 
            criterion=loss_fn, 
            optimizer=optimizer_resnet, 
            device=device,
            n_epochs=40)

resnet18_model.load_state_dict(trained_model_states)

torch.save(resnet18_model.state_dict(), 'trained_resnet18_model.pth')

print("\nTESTIRANJE RESNET18 MODELA:")

test_loss = 0.0
total = 0
correct = 0
resnet18_model.eval()

with torch.no_grad():
    for images, labels in test_dataloader:
        images = images.to(device)
        labels = labels.to(device)
        total += labels.size(0)
        outputs = resnet18_model(images) 
        _, predicted = torch.max(outputs.data, 1)
        loss = loss_fn(outputs, labels)
        test_loss += loss.item()
        correct += (predicted==labels).sum().item()
        
test_acc = correct / total
avg_test_loss = test_loss / len(test_dataloader)
print(f'Konačni rezultati - Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc:.4f}')


vgg16_model = torchvision.models.vgg16(pretrained=True)
original_conv = vgg16_model.features[0]
grayscale_conv = torch.nn.Conv2d(1, 64, kernel_size=3, padding=1)
grayscale_conv.weight.data = original_conv.weight.data.mean(dim=1, keepdim=True)
grayscale_conv.bias.data = original_conv.bias.data
vgg16_model.features[0] = grayscale_conv
num_features = vgg16_model.classifier[6].in_features
 
vgg16_model.classifier[6] = torch.nn.Sequential(
    torch.nn.Linear(num_features, 512),
    torch.nn.BatchNorm1d(512), 
    torch.nn.ReLU(),
    torch.nn.Dropout(0.5),
    torch.nn.Linear(512, 4)
)

for param in vgg16_model.features.parameters():
    param.requires_grad = False
for param in vgg16_model.classifier[0:6].parameters():
    param.requires_grad = False
for param in vgg16_model.classifier[6].parameters():
    param.requires_grad = True

vgg16_model = vgg16_model.to(device)
optimizer_vgg = torch.optim.SGD(
    filter(lambda p: p.requires_grad, vgg16_model.parameters()),
    lr=0.0003, momentum=0.9, weight_decay=0.03
)
print("\nTRENIRANJE VGG16 MODELA:")
trained_model_states = train_model(
    model=vgg16_model,
    train_loader=train_dataloader,
    val_loader=val_dataloader,
    criterion=loss_fn,
    device=device,
    optimizer=optimizer_vgg,
    n_epochs=40
)

vgg16_model.load_state_dict(trained_model_states)
torch.save(vgg16_model.state_dict(), 'trained_vgg16_model.pth')

print("\nTESTIRANJE VGG16 MODELA:")

test_loss = 0.0
total = 0
correct = 0
vgg16_model.eval()

with torch.no_grad():
    for images, labels in test_dataloader:
        images = images.to(device)
        labels = labels.to(device)
        total += labels.size(0)
        outputs = vgg16_model(images) 
        _, predicted = torch.max(outputs.data, 1)
        loss = loss_fn(outputs, labels)
        test_loss += loss.item()
        correct += (predicted==labels).sum().item()
        
test_acc = correct / total
avg_test_loss = test_loss / len(test_dataloader)
print(f'Konačni rezultati - Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc:.4f}')


ensemble_model = EnsembleModel(resnet_model=resnet18_model, vgg_model=vgg16_model)
ensemble_model = ensemble_model.to(device)
optimizer_ensemble = torch.optim.Adam(ensemble_model.fc.parameters(), lr=0.0005, weight_decay=0.05)

print("\nTRENIRANJE ENSEMBLE MODELA:")
trained_ensemble_model_states = train_model(
    model=ensemble_model,
    train_loader=train_dataloader,
    val_loader=val_dataloader,
    criterion=loss_fn,
    device=device,
    optimizer=optimizer_ensemble,
    n_epochs=40
)

ensemble_model.load_state_dict(trained_ensemble_model_states)
torch.save(ensemble_model.state_dict(), 'trained_ensemble_model.pth')


print("\nTESTIRANJE ENSEMBLE MODELA:")

test_loss = 0.0
total = 0
correct = 0
ensemble_model.eval()

with torch.no_grad():
    for images, labels in test_dataloader:
        images = images.to(device)
        labels = labels.to(device)
        total += labels.size(0)
        outputs = ensemble_model(images) 
        _, predicted = torch.max(outputs.data, 1)
        loss = loss_fn(outputs, labels)
        test_loss += loss.item()
        correct += (predicted==labels).sum().item()
        
test_acc = correct / total
avg_test_loss = test_loss / len(test_dataloader)
print(f'Konačni rezultati - Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc:.4f}')
