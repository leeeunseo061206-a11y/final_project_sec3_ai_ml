import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# 1. Transform
transform = transforms.ToTensor()
# 2. Download MNIST
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 3. Check data
print("Train data X:", train_dataset.data.shape)
print("Train data Y:", train_dataset.targets.shape)
# original data
print(train_dataset.data[0].shape)
print(train_dataset.targets[0].shape)

from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

# 1. Normalize Image Data
X_train = train_dataset.data.float() / 255.0
X_test = test_dataset.data.float() / 255.0

# 2. One-hot Encoding
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

# 3. Create TensorDataset
train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)

# 4. Create DataLoader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 5. Check Batch
images, labels = next(iter(train_loader))

print(images.shape)  # (64, 28, 28)
print(labels.shape)  # (64, 10)

# # 4. Visualize
# plt.imshow(image.squeeze(), cmap="gray")
# plt.title(f"Label: {label}")
# plt.show()

# 6. Construct the MLP
# nn.Linear(28 * 28, 128) + nn.Tanh() : Perceptron layer
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 512),
    nn.Tanh(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)

EPOCHS = 10
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
for epoch in range(EPOCHS):
    total_loss = 0.0

    for images, labels in train_loader:

        # Forward propagation
        outputs = model(images)

        # Cross-Entropy between probabilities and One-hot labels
        loss = -torch.sum(
            labels * torch.log(outputs.clamp_min(1e-8)),
            dim=1
        ).mean()

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    train_loss = total_loss / len(train_loader)
    
    # -------------------------
    # Validation
    # -------------------------
    model.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            # Forward propagation
            outputs = model(images)

            # Cross-Entropy Loss
            loss = -torch.sum(
                labels * torch.log(outputs.clamp_min(1e-8)),
                dim=1
            ).mean()

            val_loss += loss.item()

            # Predicted and Ground-truth Labels
            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)

            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader)
    val_accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")


# -------------------------
# Prediction Visualization
# -------------------------
model.eval()

test_images, labels = next(iter(test_loader))

with torch.no_grad():
    outputs = model(test_images)
    predicted = torch.argmax(outputs, dim=1)
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(test_images[i].squeeze(), cmap="gray")

    plt.title(
        f"Predicted: {predicted[i].item()}\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if predicted[i] == ground_truth[i] else "red"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()


# model_student = nn.Sequential(
   # TODO: Build your own MLP for MNIST classification
   # HINT: Use PyTorch documentation or an LLM
# )



# -------------------------
# My Own MLP Model
# -------------------------

model_my = nn.Sequential(
    nn.Flatten(),

    nn.Linear(28 * 28, 1024),
    nn.BatchNorm1d(1024),
    nn.ReLU(),
    nn.Dropout(0.05),

    nn.Linear(1024, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.05),

    nn.Linear(512, 256),
    nn.ReLU(),

    nn.Linear(256, 10)
)

# -------------------------
# My MLP Training
# -------------------------

EPOCHS_MY = 30

my_optimizer = torch.optim.Adam(
    model_my.parameters(),
    lr=0.001
)

my_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    my_optimizer,
    mode='min',
    factor=0.5,
    patience=3
)

my_train_losses = []
my_val_losses = []
best_accuracy = 0.0
best_model = None
best_epoch = 0

for epoch in range(EPOCHS_MY):

    model_my.train()

    total_loss = 0.0

    for images, labels in train_loader:

        outputs = model_my(images)

        loss = -torch.sum(
            labels * F.log_softmax(outputs, dim=1),
            dim=1
        ).mean()

        my_optimizer.zero_grad()
        loss.backward()
        my_optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)
    my_train_losses.append(train_loss)

    # Validation
    model_my.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model_my(images)

            loss = -torch.sum(
                labels * F.log_softmax(outputs, dim=1),
                dim=1
            ).mean()

            val_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)

            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader)
    val_accuracy = 100 * correct / total
    
    # 최고 정확도 모델 저장
    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_epoch = epoch + 1
        best_model = {
            key: value.clone()
            for key, value in model_my.state_dict().items()
        }

    my_val_losses.append(val_loss)
    my_scheduler.step(val_loss)

    print(
        f"My MLP Epoch [{epoch+1}/{EPOCHS_MY}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )


# -------------------------
# My MLP Loss Graph
# -------------------------

plt.figure(figsize=(8, 5))

plt.plot(my_train_losses, label="My MLP Training Loss")
plt.plot(my_val_losses, label="My MLP Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("My MLP Training and Validation Loss")

plt.legend()
plt.grid()
plt.show()


# -------------------------
# My MLP Prediction
# -------------------------

model_my.eval()

test_images, labels = next(iter(test_loader))

with torch.no_grad():
    outputs = model_my(test_images)
    predicted = torch.argmax(outputs, dim=1)
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(test_images[i].squeeze(), cmap="gray")

    plt.title(
        f"Predicted: {predicted[i].item()}\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if predicted[i] == ground_truth[i] else "red"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()



# -------------------------
# CNN Data Preparation
# -------------------------

X_train_cnn = X_train.unsqueeze(1)
X_test_cnn = X_test.unsqueeze(1)

# CNN용 Dataset
train_data_cnn = TensorDataset(X_train_cnn, y_train)
test_data_cnn = TensorDataset(X_test_cnn, y_test)

# CNN용 DataLoader
train_loader_cnn = DataLoader(
    train_data_cnn,
    batch_size=64,
    shuffle=True
)

test_loader_cnn = DataLoader(
    test_data_cnn,
    batch_size=64,
    shuffle=False
)

print("CNN Train data:", X_train_cnn.shape)
print("CNN Test data:", X_test_cnn.shape)

# -------------------------
# CNN Model
# -------------------------

cnn_model = nn.Sequential(

    # 첫 번째 Convolution Layer
    nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    # 두 번째 Convolution Layer
    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    # Fully Connected Layer
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 128),
    nn.ReLU(),
    nn.Dropout(0.2),

    # Output Layer
    nn.Linear(128, 10)
)

# -------------------------
# CNN Training Configuration
# -------------------------

EPOCHS_CNN = 30

cnn_optimizer = torch.optim.Adam(
    cnn_model.parameters(),
    lr=0.001
)

cnn_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    cnn_optimizer,
    mode='min',
    factor=0.5,
    patience=3
)

cnn_train_losses = []
cnn_val_losses = []

# -------------------------
# CNN Training
# -------------------------

for epoch in range(EPOCHS_CNN):

    cnn_model.train()

    total_loss = 0.0

    for images, labels in train_loader_cnn:

        # Forward propagation
        outputs = cnn_model(images)

        # Cross-Entropy Loss
        loss = -torch.sum(
            labels * F.log_softmax(outputs, dim=1),
            dim=1
        ).mean()

        # Backpropagation
        cnn_optimizer.zero_grad()
        loss.backward()
        cnn_optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader_cnn)
    cnn_train_losses.append(train_loss)

    # -------------------------
    # Validation
    # -------------------------

    cnn_model.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader_cnn:

            outputs = cnn_model(images)

            loss = -torch.sum(
                labels * F.log_softmax(outputs, dim=1),
                dim=1
            ).mean()

            val_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)

            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader_cnn)
    val_accuracy = 100 * correct / total

    cnn_val_losses.append(val_loss)

    cnn_scheduler.step(val_loss)

    print(
        f"CNN Epoch [{epoch+1}/{EPOCHS_CNN}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )
    
    # -------------------------
# CNN Loss Graph
# -------------------------

plt.figure(figsize=(8, 5))

plt.plot(cnn_train_losses, label="CNN Training Loss")
plt.plot(cnn_val_losses, label="CNN Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Training and Validation Loss")

plt.legend()
plt.grid()
plt.show()

# -------------------------
# CNN Prediction Visualization
# -------------------------

cnn_model.eval()

test_images, labels = next(iter(test_loader_cnn))

with torch.no_grad():
    outputs = cnn_model(test_images)
    predicted = torch.argmax(outputs, dim=1)
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(test_images[i].squeeze(), cmap="gray")

    plt.title(
        f"Predicted: {predicted[i].item()}\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if predicted[i] == ground_truth[i] else "red"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()



# -------------------------
# My Handwriting Prediction
# -------------------------

import os
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HANDWRITING_DIR = os.path.join(BASE_DIR, "my_handwriting")

handwriting_transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

model_my.eval()
cnn_model.eval()

plt.figure(figsize=(15, 8))

for i in range(10):

    image_path = os.path.join(HANDWRITING_DIR, f"{i}.png")

    image = Image.open(image_path).convert("L")

    image_tensor = handwriting_transform(image)

    # MLP 예측
    with torch.no_grad():

        mlp_output = model_my(image_tensor.unsqueeze(0))
        mlp_predicted = torch.argmax(mlp_output, dim=1).item()

        # CNN 예측
    cnn_input = image_tensor.unsqueeze(0)
    cnn_output = cnn_model(cnn_input)
    cnn_predicted = torch.argmax(cnn_output, dim=1).item()

    # 결과 출력
    print(
        f"실제 숫자: {i} | "
        f"MLP 예측: {mlp_predicted} | "
        f"CNN 예측: {cnn_predicted}"
    )

    # 이미지와 예측 결과 시각화
    plt.subplot(2, 5, i + 1)

    plt.imshow(image_tensor.squeeze(), cmap="gray")

    plt.title(
        f"Actual: {i}\n"
        f"MLP: {mlp_predicted} | CNN: {cnn_predicted}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()