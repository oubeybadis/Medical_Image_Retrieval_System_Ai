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
import ssl
import certifi
import csv
    
# Force Python SSL to use certifi's CA bundle and fall back to an unverified context if needed.
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
try:
    ssl._create_default_https_context = ssl.create_default_context(cafile=certifi.where())
except Exception:
    ssl._create_default_https_context = ssl._create_unverified_context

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
    try:
        model = models.densenet121(pretrained=True)
        pretrained_loaded = True
    except Exception:
        model = models.densenet121(pretrained=False)
        pretrained_loaded = False
    
    # Remove classification layer to get embeddings
    model.classifier = nn.Identity()
    model.eval()
    return model, pretrained_loaded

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

@st.cache_data
def load_image_notes(image_folder):
    """Load doctor notes for images from notes.csv or sidecar text files."""
    notes_by_name = {}
    csv_path = os.path.join(image_folder, "notes.csv")

    if os.path.exists(csv_path):
        try:
            with open(csv_path, newline='', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    key = (row.get('image') or row.get('filename') or '').strip()
                    note = (row.get('note') or row.get('notes') or '').strip()
                    if key:
                        notes_by_name[key] = note
        except Exception:
            pass

    for ext in ['*.txt', '*.md']:
        for note_path in glob.glob(os.path.join(image_folder, ext)):
            base = os.path.splitext(os.path.basename(note_path))[0]
            if base not in notes_by_name:
                try:
                    with open(note_path, 'r', encoding='utf-8') as f:
                        notes_by_name[base] = f.read().strip()
                except Exception:
                    notes_by_name[base] = ''

    return notes_by_name


def get_image_note(image_path, notes_by_name):
    """Return the note for a single image path."""
    basename = os.path.basename(image_path)
    key = os.path.splitext(basename)[0]
    return notes_by_name.get(basename) or notes_by_name.get(key) or "No doctor note available."


def save_notes_csv(image_folder, image_paths, notes):
    """Persist notes in a notes.csv file inside the image folder."""
    rows = []
    for image_path, note in zip(image_paths, notes):
        rows.append({
            'image': os.path.basename(image_path),
            'note': note
        })

    csv_path = os.path.join(image_folder, "notes.csv")
    try:
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['image', 'note'])
            writer.writeheader()
            writer.writerows(rows)
    except Exception as e:
        st.warning(f"Could not save notes to {csv_path}: {e}")


def update_image_note(image_folder, image_path, new_note, image_paths, notes):
    """Update a single image note in session and on disk."""
    basename = os.path.basename(image_path)
    try:
        index = image_paths.index(image_path)
    except ValueError:
        try:
            index = image_paths.index(os.path.join(image_folder, basename))
        except ValueError:
            return False

    notes[index] = new_note
    save_notes_csv(image_folder, image_paths, notes)
    return True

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
        return None, None, None

    notes_by_name = load_image_notes(image_folder)
    
    # Extract embeddings
    embeddings = []
    valid_paths = []
    notes = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, img_path in enumerate(image_paths):
        status_text.text(f"Processing {i+1}/{len(image_paths)}: {os.path.basename(img_path)}")
        
        emb = extract_embedding(img_path, _model, _transform)
        
        if emb is not None:
            embeddings.append(emb)
            valid_paths.append(img_path)
            notes.append(get_image_note(img_path, notes_by_name))
        
        progress_bar.progress((i + 1) / len(image_paths))
    
    status_text.empty()
    progress_bar.empty()
    
    if len(embeddings) == 0:
        return None, None, None
    
    return np.array(embeddings), valid_paths, notes

# ============================================
# 4. SIMILARITY SEARCH
# ============================================

def search_similar_images(query_embedding, database_embeddings, image_paths, notes, top_k=5):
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
            'similarity_percent': similarities[idx] * 100,
            'note': notes[idx]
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
        model, pretrained_loaded = load_model()
        transform = get_transform()

    if not pretrained_loaded:
        st.warning("Unable to download pretrained weights. The app will use an untrained DenseNet121 model, so results may be less accurate.")
    
    # Sidebar - Database setup
    st.sidebar.header("⚙️ Configuration")
    
    # Option 1: Use sample images folder
    use_sample = st.sidebar.checkbox("Use sample images folder", value=True)
    
    if use_sample:
        image_folder = st.sidebar.text_input(
            "Image folder path:", 
            value="demo2",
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
                embeddings, paths, notes = build_database(image_folder, model, transform)
                
                if embeddings is not None:
                    st.session_state['embeddings'] = embeddings
                    st.session_state['image_paths'] = paths
                    st.session_state['notes'] = notes
                    st.session_state['image_folder'] = image_folder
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
                            results = search_similar_images(
                                query_emb,
                                st.session_state['embeddings'],
                                st.session_state['image_paths'],
                                st.session_state.get('notes', []),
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
                            with st.container():
                                img = Image.open(result['image_path'])
                                st.image(img, use_container_width=True)
                                st.markdown(f"**Rank #{result['rank']}**")
                                similarity = result['similarity_percent']
                                if similarity > 90:
                                    color = "green"
                                elif similarity > 75:
                                    color = "orange"
                                else:
                                    color = "red"
                                st.markdown(f":{color}[**{similarity:.1f}% Match**]")
                                st.caption(os.path.basename(result['image_path']))
                                st.markdown(f"**Doctor note:** {result['note']}")
                                with st.expander("View details"):
                                    st.image(Image.open(result['image_path']), use_column_width=True)
                                    st.markdown(f"**Similarity:** {result['similarity_percent']:.1f}%")
                                    st.markdown(f"**Existing note:** {result['note']}")

                                    edited_note = st.text_area(
                                        "Update doctor note for this case:",
                                        value=result['note'],
                                        key=f"edit_note_{i+j}",
                                        height=180
                                    )

                                    if st.button("Save note", key=f"save_note_{i+j}"):
                                        if 'image_folder' in st.session_state and 'image_paths' in st.session_state and 'notes' in st.session_state:
                                            updated = update_image_note(
                                                st.session_state['image_folder'],
                                                result['image_path'],
                                                edited_note,
                                                st.session_state['image_paths'],
                                                st.session_state['notes']
                                            )
                                            if updated:
                                                st.session_state['results'][i+j]['note'] = edited_note
                                                st.session_state['notes'][i+j] = edited_note
                                                st.success("Doctor note saved successfully.")
                                            else:
                                                st.error("Failed to save note.")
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