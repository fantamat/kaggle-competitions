import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import torch.nn.functional as F

import numpy as np
import datetime
import time
import os


# Hyperparameters
RESBLOCK_COUNT = 3


class ResNetBlock(nn.Module):
    def __init__(self, dim, dropout_rate):
        super(ResNetBlock, self).__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.fc1(x)))
        out = self.dropout(out)
        out = self.bn2(self.fc2(out))
        out += residual  # Residual connection
        out = F.relu(out)
        return out
    

class ResNetModule(nn.Module):
    def __init__(self, dim, block_count, dropout_rate):
        super(ResNetModule, self).__init__()
        self.layers = nn.ModuleList()
        for block_idx in range(block_count):
            self.layers.append(ResNetBlock(dim, dropout_rate))
            
    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer(out)
        return out



# Resnet Model Architecture
class Resnet(nn.Module):
    def __init__(
            self, 
            input_size, 
            num_classes,
            resblock_count=RESBLOCK_COUNT,
            dropout_rate=0.001, 
        ):
        super(Resnet, self).__init__()

        self.resnet = ResNetModule(
            dim=input_size,
            block_count=resblock_count,
            dropout_rate=dropout_rate
        )

        self.classifier = nn.Sequential(
            nn.Linear(input_size, num_classes),
            nn.Softmax(dim=1)
        )
        
    
    def forward(self, x):
        resnet_out = self.resnet(x)
        output = self.classifier(resnet_out)
        return output
    

class RegResnet(nn.Module):
    def __init__(
            self, 
            input_size, 
            output_size,
            resblock_count=RESBLOCK_COUNT,
            dropout_rate=0.001, 
            final_func=nn.Tanh()
        ):
        super(RegResnet, self).__init__()

        self.resnet = ResNetModule(
            dim=input_size,
            block_count=resblock_count,
            dropout_rate=dropout_rate
        )

        self.regressor = nn.Sequential(
            nn.Linear(input_size, output_size),
            final_func
        )
        
    
    def forward(self, x):
        resnet_out = self.resnet(x)
        output = self.regressor(resnet_out)
        return output
    






def train(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    PROJECT_DIR,
    init_lr = 0.001,
    num_epochs = 1000,
    min_epochs = 100,  # Minimum epochs before early stopping can trigger
    patience = 10,  # Early stopping patience
    batch_size = 1024,
    is_classification=True,
    class_weights=None,
    model_name=None,

):
    
    # Check if CUDA is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Prepare data for training
    # Split the data

    print("Data splits:")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_test.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    X_val_tensor = torch.FloatTensor(X_test).to(device)
    y_val_tensor = torch.FloatTensor(y_test).to(device)

    # Create data loaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    print(f"Batch size: {batch_size}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")


    # Define training configuration and loss function with class weights


    # TensorBoard logging setup for gradient norm
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(log_dir=os.path.join(PROJECT_DIR, 'runs', f'training_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'))

    def log_gradient_norm(model, step):
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        writer.add_scalar('Gradient/TotalNorm', total_norm, step)


    # Weighted CrossEntropyLoss for imbalanced classes
    if is_classification:
        if class_weights is None:
            criterion = nn.CrossEntropyLoss()
        else:
            class_weights_tensor = torch.FloatTensor(class_weights).to(device)
            criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    else:
        criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=init_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=8, factor=0.5)

    # Training tracking
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    best_val_loss = float('inf')
    best_val_accuracy = 0.0
    patience_counter = 0

    print("Training Configuration:")
    print(f"Epochs: {num_epochs}")
    print(f"Early stopping patience: {patience}")
    print(f"Optimizer: Adam with lr=1e-3, weight_decay=1e-4")
    print(f"Scheduler: ReduceLROnPlateau (patience=8, factor=0.5)")
    print(f"Loss function: CrossEntropyLoss with class weights")


    if model_name is None:
        model_name = f"model_{datetime.datetime().strftime('%Y%m%d_%H%M')}"

    model_path = os.path.join(PROJECT_DIR, "data", model_name)

    os.makedirs(model_path, exist_ok=True)

    best_model_path = os.path.join(model_path, f'{datetime.datetime.now().strftime("%y%m%d")}_best_model.pth')
    
    # Training loop
    def train_epoch(model, train_loader, criterion, optimizer, global_step=0):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        global train_step_time
        
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            
            # Forward pass
            output = model(data)
            
            # Convert probabilities to class labels for loss calculation
            target_labels = torch.argmax(target, dim=1)
            loss = criterion(output, target_labels)
            
            # Backward pass
            loss.backward()
            # Log gradient norm to TensorBoard
            log_gradient_norm(model, global_step + batch_idx)
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target_labels.size(0)
            correct += (predicted == target_labels).sum().item()

            # Log batch loss and accuracy to TensorBoard
            batch_acc = (predicted == target_labels).float().mean().item()

            if train_step_time + 10 < time.time():
                train_step_time = time.time()
                print(f"    {datetime.datetime.now().isoformat()} Batch {batch_idx+1}/{len(train_loader)}")
        
        avg_loss = total_loss / len(train_loader)
        # Log epoch loss and accuracy to TensorBoard
        writer.add_scalar('Train/EpochLoss', avg_loss, global_step)

        if is_classification:
            avg_acc = 100. * correct / total
            writer.add_scalar('Train/EpochAccuracy', avg_acc, global_step)
            return avg_loss, avg_acc
        else:
            return avg_loss, 0

    def validate_epoch(model, val_loader, criterion, global_step=0):
        model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                output = model(data)
                target_labels = torch.argmax(target, dim=1)
                loss = criterion(output, target_labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target_labels.size(0)
                correct += (predicted == target_labels).sum().item()
        avg_loss = total_loss / len(val_loader)

        # Log validation loss and accuracy to TensorBoard
        writer.add_scalar('Val/EpochLoss', avg_loss, global_step)
        
        if is_classification:
            avg_acc = 100. * correct / total
            writer.add_scalar('Val/EpochAccuracy', avg_acc, global_step)
            return avg_loss, avg_acc
        else:
            return avg_loss, 0



    global_step = 0
    for epoch in range(num_epochs):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, global_step=global_step)
        # Validate
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, global_step=global_step)
        global_step += 1
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Store metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        # Print progress
        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
        print('-' * 50)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_accuracy = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), best_model_path)

        else:
            if epoch >= min_epochs:
                patience_counter += 1
        
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break

    print("Training completed!")

    model.load_state_dict(torch.load(best_model_path))

    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    val_predictions = []
    

    for data, target in val_loader:
        with torch.no_grad():
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            labels = torch.argmax(target, dim=1)
            
            val_predictions.extend(predicted.cpu().numpy())
            val_predictions.extend(labels.cpu().numpy())


    train_predictions = []    
    for data, target in train_loader:
        with torch.no_grad():
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            labels = torch.argmax(target, dim=1)
            
            train_predictions.extend(predicted.cpu().numpy())
            train_predictions.extend(labels.cpu().numpy())

    return model, train_losses, val_losses, train_accuracies, val_accuracies, best_val_accuracy, best_model_path, val_predictions, train_predictions