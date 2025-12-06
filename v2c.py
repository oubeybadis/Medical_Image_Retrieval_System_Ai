# app.py - Complete Medical Image Retrieval System
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
import glob

# Page config
st.set_page_config(
    page_title="Medical Image Retrieval",
    page_icon="🏥",
    layout="wide"
)

# ============================================
# 1. MODEL SETUP (Pre-trained DenseNet121)
# ============================================

@st.cache_resource
def load_model():
    """Load pre-trained DenseNet121 (ImageNet weights)"""
    # Using ImageNet pre-trained model (works for medical images too!)
    model = models.densenet121(pretrained=True)
    
    # Remove classification layer to get embeddings
    model.classifier = nn.Identity()
    
    model.eval()
    return model

@st.cache_resource
def get_transform():
    """Image preprocessing pipeline"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),  # Convert grayscale to RGB
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

# ============================================
# 2. EMBEDDING EXTRACTION
# ============================================

def extract_embedding(image, model, transform):
    """Extract 1024-D embedding from image"""
    try:
        # Preprocess
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        img_tensor = transform(image).unsqueeze(0)
        
        # Extract embedding
        with torch.no_grad():
            embedding = model(img_tensor)
        
        return embedding.squeeze().numpy()
    
    except Exception as e:
        st.error(f"Error extracting embedding: {e}")
        return None

# ============================================
# 3. DATABASE MANAGEMENT
# ============================================

@st.cache_data
def build_database(image_folder, _model, _transform):
    """Build embedding database from image folder"""
    
    # Get all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(image_folder, ext)))
        image_paths.extend(glob.glob(os.path.join(image_folder, ext.upper())))
    
    if len(image_paths) == 0:
        return None, None
    
    # Extract embeddings
    embeddings = []
    valid_paths = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, img_path in enumerate(image_paths):
        status_text.text(f"Processing {i+1}/{len(image_paths)}: {os.path.basename(img_path)}")
        
        emb = extract_embedding(img_path, _model, _transform)
        
        if emb is not None:
            embeddings.append(emb)
            valid_paths.append(img_path)
        
        progress_bar.progress((i + 1) / len(image_paths))
    
    status_text.empty()
    progress_bar.empty()
    
    if len(embeddings) == 0:
        return None, None
    
    return np.array(embeddings), valid_paths

# ============================================
# 4. SIMILARITY SEARCH
# ============================================

def search_similar_images(query_embedding, database_embeddings, image_paths, top_k=5):
    """Find top-k most similar images using cosine similarity"""
    
    # Calculate cosine similarity
    similarities = cosine_similarity([query_embedding], database_embeddings)[0]
    
    # Get top-k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for rank, idx in enumerate(top_indices, 1):
        results.append({
            'rank': rank,
            'image_path': image_paths[idx],
            'similarity': similarities[idx],
            'similarity_percent': similarities[idx] * 100
        })
    
    return results

# ============================================
# 5. STREAMLIT UI
# ============================================

def main():
    # Header
    st.title("🏥 Medical Image Retrieval System")
    st.markdown("**Upload a medical image to find similar cases in the database**")
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading AI model..."):
        model = load_model()
        transform = get_transform()
    
    # Sidebar - Database setup
    st.sidebar.header("⚙️ Configuration")
    
    # Option 1: Use sample images folder
    use_sample = st.sidebar.checkbox("Use sample images folder", value=True)
    
    if use_sample:
        image_folder = st.sidebar.text_input(
            "Image folder path:", 
            value="demo_images",
            help="Folder containing medical images"
        )
    else:
        # Option 2: Upload images
        st.sidebar.info("Upload feature coming soon! Please use folder option.")
        image_folder = None
    
    # Build database button
    if image_folder and os.path.exists(image_folder):
        if st.sidebar.button("🔨 Build Database", type="primary"):
            with st.spinner("Building embedding database..."):
                embeddings, paths = build_database(image_folder, model, transform)
                
                if embeddings is not None:
                    st.session_state['embeddings'] = embeddings
                    st.session_state['image_paths'] = paths
                    st.sidebar.success(f"✅ Database built! {len(paths)} images indexed")
                else:
                    st.sidebar.error("❌ No valid images found")
    else:
        st.sidebar.warning("⚠️ Please provide a valid image folder")
    
    # Show database stats
    if 'embeddings' in st.session_state:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📊 Database Stats")
        st.sidebar.write(f"**Images:** {len(st.session_state['image_paths'])}")
        st.sidebar.write(f"**Embedding dim:** {st.session_state['embeddings'].shape[1]}")
        st.sidebar.write(f"**Similarity metric:** Cosine")
    
    # Main area - Query interface
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📤 Upload Query Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload a medical image to search"
        )
        
        if uploaded_file:
            query_image = Image.open(uploaded_file).convert('RGB')
            st.image(query_image, caption="Query Image", use_container_width=True)
            
            # Search settings
            top_k = st.slider("Number of results:", 1, 20, 5)
            
            # Search button
            if st.button("🔍 Search Similar Images", type="primary"):
                if 'embeddings' not in st.session_state:
                    st.error("⚠️ Please build the database first!")
                else:
                    with st.spinner("Searching..."):
                        # Extract query embedding
                        query_emb = extract_embedding(query_image, model, transform)
                        
                        if query_emb is not None:
                            # Search
                            results = search_similar_images(
                                query_emb,
                                st.session_state['embeddings'],
                                st.session_state['image_paths'],
                                top_k=top_k
                            )
                            
                            st.session_state['results'] = results
                        else:
                            st.error("Failed to process query image")
    
    with col2:
        st.subheader("📊 Search Results")
        
        if 'results' in st.session_state:
            results = st.session_state['results']
            
            # Display results in grid
            num_cols = 3
            for i in range(0, len(results), num_cols):
                cols = st.columns(num_cols)
                
                for j, col in enumerate(cols):
                    if i + j < len(results):
                        result = results[i + j]
                        
                        with col:
                            # Load and display image
                            img = Image.open(result['image_path'])
                            st.image(img, use_container_width=True)
                            
                            # Show metrics
                            st.markdown(f"**Rank #{result['rank']}**")
                            
                            # Similarity score with color
                            similarity = result['similarity_percent']
                            if similarity > 90:
                                color = "green"
                            elif similarity > 75:
                                color = "orange"
                            else:
                                color = "red"
                            
                            st.markdown(f":{color}[**{similarity:.1f}% Match**]")
                            
                            # Filename
                            st.caption(os.path.basename(result['image_path']))
                            
                            st.markdown("---")
        else:
            st.info("👆 Upload an image and click 'Search Similar Images' to see results")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    ### 💡 How to use:
    1. Create a folder with medical images (e.g., `sample_images/`)
    2. Enter the folder path in the sidebar
    3. Click **Build Database** to index all images
    4. Upload a query image and click **Search**
    
    ### 🧠 Technical Details:
    - **Model:** DenseNet121 pre-trained on ImageNet
    - **Embeddings:** 1024-dimensional feature vectors
    - **Similarity:** Cosine similarity (0-100%)
    - **No training required!** Works out-of-the-box
    """)

if __name__ == "__main__":
    main()