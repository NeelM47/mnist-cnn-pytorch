import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os
from torchsummary import summary

from src.data_loader import get_data_loaders
from src.model import CNN
from src.trainer import train_model, evaluate_model

def plot_history(history):
    if not os.path.exists('output'):
        os.makedirs('output')
        
    plt.figure(figsize=(12, 5))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.savefig('output/training_curves.png')
    print("Plots saved to output/training_curves.png")

def main():
    # 1. Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. Prepare Data
    train_loader, val_loader, test_loader = get_data_loaders()
    
    # 3. Initialize Model
    model = CNN().to(device)
    
    # Print Summary (Input size 1x28x28)
    summary(model, (1, 28, 28))
    
    # 4. Define Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    # 5. Train
    print("Starting Training...")
    # 1 epoch of MNIST (60k images) with batch 50 = 1200 iterations.
    # Assignment suggests 1000-5000 iterations. 
    # 5 epochs = 6000 iterations.
    history = train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs=5)
    
    # 6. Plot Results
    plot_history(history)
    
    # 7. Final Evaluation
    test_acc = evaluate_model(model, test_loader, device)
    print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")
    
    # 8. Save Model
    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), 'models/mnist_cnn.pth')
    print("Model saved to models/mnist_cnn.pth")

if __name__ == "__main__":
    main()
