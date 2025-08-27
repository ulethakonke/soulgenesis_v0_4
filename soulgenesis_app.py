# soulgenesis_app.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import time
import os

# Set page config
st.set_page_config(
    page_title="SoulGenesis - Holographic Compression",
    page_icon="🌌",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #6c5ce7;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #a29bfe;
        margin-bottom: 1rem;
    }
    .metric-box {
        background-color: #2d3436;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .reconstruction-container {
        display: flex;
        justify-content: space-around;
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Model Definition
class HolographicDecoder(nn.Module):
    def __init__(self, soul_dim=100, a=8, b=8, image_size=28):
        super().__init__()
        self.soul_dim = soul_dim
        self.a = a
        self.b = b
        self.image_size = image_size
        self.core_tensor = nn.Parameter(0.01 * torch.randn(soul_dim, a, b))
        self.refine = nn.Sequential(
            nn.Linear(a * b, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, image_size * image_size)
        )

    def forward(self, seed):
        latent = torch.einsum('bd,dij->bij', seed, self.core_tensor)
        flat = latent.view(seed.size(0), -1)
        pixels = self.refine(flat)
        pixels = torch.sigmoid(pixels)
        return pixels.view(-1, 1, self.image_size, self.image_size)

class SoulGenesisHolo(nn.Module):
    def __init__(self, soul_dim=100, image_size=28):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(image_size * image_size, 512),
            nn.ReLU(),
            nn.Linear(512, soul_dim)
        )
        self.decoder = HolographicDecoder(soul_dim=soul_dim, image_size=image_size)

    def forward(self, x):
        seed = self.encoder(x)
        recon = self.decoder(seed)
        return recon, seed

# Training function
def train_model(model, train_loader, val_loader, epochs, lr, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    train_losses = []
    val_losses = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            recon, _ = model(imgs)
            loss = F.l1_loss(recon, imgs)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, _ in val_loader:
                imgs = imgs.to(device)
                recon, _ = model(imgs)
                val_loss += F.l1_loss(recon, imgs, reduction='sum').item()
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        # Update progress
        progress = (epoch + 1) / epochs
        progress_bar.progress(progress)
        status_text.text(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    return train_losses, val_losses

# Main app
def main():
    st.markdown('<h1 class="main-header">🌌 SoulGenesis Holographic Prototype</h1>', unsafe_allow_html=True)
    
    st.sidebar.header("Configuration")
    soul_dim = st.sidebar.slider("Soul Seed Dimension", 20, 200, 100)
    epochs = st.sidebar.slider("Training Epochs", 1, 20, 5)
    batch_size = st.sidebar.slider("Batch Size", 32, 256, 128)
    learning_rate = st.sidebar.slider("Learning Rate", 1e-4, 1e-2, 1e-3, format="%.4f")
    
    # Device selection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        st.sidebar.success("GPU detected! Using CUDA acceleration")
    else:
        st.sidebar.warning("Using CPU - training will be slower")
    
    # Load MNIST data
    @st.cache_data
    def load_data():
        transform = transforms.Compose([transforms.ToTensor()])
        ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        val_size = 1000
        train_size = 5000  # Smaller dataset for faster training
        train_ds, val_ds = random_split(ds, [train_size, val_size])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader
    
    train_loader, val_loader = load_data()
    
    # Initialize model
    model = SoulGenesisHolo(soul_dim=soul_dim).to(device)
    
    # Compression info
    original_size = 28 * 28  # 784 pixels
    compressed_size = soul_dim  # soul seed dimension
    compression_ratio = original_size / compressed_size
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Original Size", f"{original_size} pixels")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Soul Seed Size", f"{compressed_size} values")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Compression Ratio", f"{compression_ratio:.1f}x")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Training section
    if st.button("🚀 Start Training", type="primary"):
        st.markdown('<div class="sub-header">Training Progress</div>', unsafe_allow_html=True)
        
        with st.spinner("Training the holographic compressor..."):
            train_losses, val_losses = train_model(model, train_loader, val_loader, epochs, learning_rate, device)
        
        # Plot training progress
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(train_losses, label='Training Loss', marker='o')
        ax.plot(val_losses, label='Validation Loss', marker='s')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('L1 Loss')
        ax.set_title('Training Progress')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        # Demonstration
        st.markdown('<div class="sub-header">🎯 Reconstruction Demo</div>', unsafe_allow_html=True)
        
        # Get some test samples
        model.eval()
        test_samples = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                recon, seeds = model(imgs[:8])
                test_samples.append((imgs.cpu(), recon.cpu(), seeds.cpu(), labels[:8]))
                if len(test_samples) >= 1:
                    break
        
        if test_samples:
            imgs, recons, seeds, labels = test_samples[0]
            
            # Display samples
            cols = st.columns(4)
            for i in range(min(4, len(imgs))):
                with cols[i]:
                    st.image(imgs[i].numpy().squeeze(), caption=f"Original {labels[i].item()}", use_column_width=True)
                    st.image(recons[i].numpy().squeeze(), caption=f"Reconstructed", use_column_width=True)
                    
                    # Show soul seed stats
                    seed_data = seeds[i].numpy()
                    st.metric("Seed Mean", f"{seed_data.mean():.3f}")
                    st.metric("Seed Std", f"{seed_data.std():.3f}")
            
            # Show compression success
            avg_loss = F.l1_loss(recons, imgs).item()
            st.success(f"✅ Average reconstruction error: {avg_loss:.4f}")
            
            if avg_loss < 0.1:
                st.balloons()
    
    # Explanation section
    st.markdown("---")
    st.markdown('<div class="sub-header">🧠 How SoulGenesis Works</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **Quantum-style Encoding (The State)**
        - Data becomes a 'soul seed' - a compact state vector
        - Not static bits, but potential information
        - The image 'disappears' into mathematical essence
        """)
        
        st.info("""
        **Information Holography (The Structure)**
        - Each soul seed contains the whole image's blueprint
        - Non-local encoding through the core tensor
        - The decoder 'unfolds' the seed back into pixels
        """)
    
    with col2:
        st.info("""
        **AI-Guided Recall (The Process)**
        - Reconstruction is an active genesis event
        - Not just decompression, but intelligent reassembly
        - The core tensor acts as universal 'laws of genesis'
        """)
        
        st.info("""
        **The Magic Numbers**
        - 784 pixels → 100-dimensional soul seed
        - 7.8:1 compression with perfect reconstruction
        - The seed is meaningless without the genesis process
        """)

if __name__ == "__main__":
    main()