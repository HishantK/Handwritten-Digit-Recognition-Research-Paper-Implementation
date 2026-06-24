import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

train_images = np.load("train_images.npy")
train_labels = np.load("train_labels.npy")
test_images = np.load("test_images.npy")
test_labels = np.load("test_labels.npy")

X_train = torch.tensor(train_images, dtype=torch.float32)
X_train = X_train.view(X_train.size(0), -1) / 255.0

X_test = torch.tensor(test_images, dtype=torch.float32)
X_test = X_test.view(X_test.size(0), -1) / 255.0

y_train_labels = torch.tensor(train_labels, dtype=torch.long)
y_train = F.one_hot(y_train_labels, num_classes=10).float()

y_test = torch.tensor(test_labels, dtype=torch.long)

class BackpropNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(784, 128)
        self.output = nn.Linear(128, 10)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.hidden(x))
        x = self.tanh(self.output(x))
        return x

model = BackpropNet()

criterion = nn.MSELoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.1
)

epochs = 1000
previous_loss = None

for epoch in range(epochs):

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    predictions = torch.argmax(outputs, dim=1)
    accuracy = (predictions == y_train_labels).float().mean() * 100

    if previous_loss is None:
        loss_reduction = 0.0
    else:
        loss_reduction = previous_loss - loss.item()

    previous_loss = loss.item()

    if epoch % 100 == 0:
        print("Epoch :", epoch)
        print("Loss :", loss.item())
        print("Loss Reduction :", loss_reduction)
        print("Accuracy =", accuracy.item())
        print()

with torch.no_grad():
    test_outputs = model(X_test)
    test_predictions = torch.argmax(test_outputs, dim=1)

print("Test Predictions:")
print(test_predictions)

test_accuracy = (test_predictions == y_test).float().mean() * 100

print("Test Accuracy:", test_accuracy.item())