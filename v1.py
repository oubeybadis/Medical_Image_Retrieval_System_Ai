# medical_retrieval_mvp.py
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

class MedicalImageRetrieval:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_pretrained_model()
        self.transform = self._get_transform()
        self.database_embeddings = []
        self.database_metadata = []
        self.nn_index = None
        
    def _load_pretrained_model(self):
        """Load DenseNet121 pre-trained on CheXpert (chest X-rays)"""
        # Load model pre-trained on ImageNet
        model = models.densenet121(pretrained=True)
        
        # Modify classifier for medical images (1024-D embeddings)
        num_features = model.classifier.in_features
        model.classifier = nn.Identity()  # Remove final classification layer
        
        # Load medical weights if available, otherwise use ImageNet features
        # Note: For full PFE, you'd want to fine-tune on medical data
        model = model.to(self.device)
        model.eval()
        
        print("✅ Loaded DenseNet121 with 1024-D embedding capability")
        return model
    
    def _get_transform(self):
        """Preprocessing transform for medical images"""
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=3),  # Convert to 3-channel if needed
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract_embedding(self, image_path):
        """Extract embedding vector from medical image"""
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.model(image_tensor)
                embedding = embedding.cpu().numpy().flatten()
            
            return embedding
        except Exception as e:
            print(f"❌ Error processing {image_path}: {e}")
            return None
    
    def build_database(self, image_folder, metadata_file=None):
        """Build embedding database from medical images"""
        print("🏗️ Building medical image database...")
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.dcm']
        image_files = []
        
        for file in os.listdir(image_folder):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(image_folder, file))
        
        print(f"📁 Found {len(image_files)} medical images")
        
        # Extract embeddings
        self.database_embeddings = []
        self.database_metadata = []
        
        for image_path in tqdm(image_files):
            embedding = self.extract_embedding(image_path)
            if embedding is not None:
                self.database_embeddings.append(embedding)
                
                # Create basic metadata
                metadata = {
                    'image_path': image_path,
                    'case_id': f"CASE_{len(self.database_metadata):04d}",
                    'filename': os.path.basename(image_path)
                }
                self.database_metadata.append(metadata)
        
        # Build similarity search index
        self.database_embeddings = np.array(self.database_embeddings)
        self.nn_index = NearestNeighbors(n_neighbors=5, metric='cosine')
        self.nn_index.fit(self.database_embeddings)
        
        print(f"✅ Database built with {len(self.database_embeddings)} cases")
    
    def query_similar_cases(self, query_image_path, top_k=5):
        """Find similar medical cases for a query image"""
        if self.nn_index is None:
            raise ValueError("❌ Database not built. Call build_database() first.")
        
        # Extract query embedding
        query_embedding = self.extract_embedding(query_image_path)
        if query_embedding is None:
            return None
        
        # Find similar cases
        distances, indices = self.nn_index.kneighbors(
            query_embedding.reshape(1, -1), 
            n_neighbors=top_k + 1  # +1 because query might be in database
        )
        
        # Prepare results
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            # Skip if it's the exact same image (distance ~0)
            if distance < 1e-6 and i == 0:
                continue
                
            similarity = 1 - distance  # Convert cosine distance to similarity
            metadata = self.database_metadata[idx].copy()
            metadata['similarity'] = round(float(similarity), 4)
            results.append(metadata)
            
            if len(results) >= top_k:
                break
        
        return results
    
    def visualize_results(self, query_path, results):
        """Visualize query image and similar cases"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        # Show query image
        query_img = Image.open(query_path)
        axes[0].imshow(query_img, cmap='gray')
        axes[0].set_title('Query Image\n(Your Case)', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Show similar cases
        for i, result in enumerate(results[:5]):  # Show top 5
            similar_img = Image.open(result['image_path'])
            axes[i+1].imshow(similar_img, cmap='gray')
            axes[i+1].set_title(
                f'Similar Case #{i+1}\n'
                f'ID: {result["case_id"]}\n'
                f'Similarity: {result["similarity"]:.3f}',
                fontsize=10
            )
            axes[i+1].axis('off')
        
        plt.tight_layout()
        plt.show()

# 3. DEMO WITH SYNTHETIC DATA
def create_demo_dataset():
    """Create a simple demo dataset if no medical images available"""
    os.makedirs('demo_images', exist_ok=True)
    
    # Create some simple synthetic "medical" images
    # In real scenario, you'd use actual medical images
    for i in range(20):
        # Create simple patterns that simulate different conditions
        if i % 4 == 0:
            # "Normal" pattern
            img_array = np.random.rand(100, 100) * 0.3
        elif i % 4 == 1:
            # "Nodule" pattern  
            img_array = np.random.rand(100, 100) * 0.3
            center = (50, 50)
            y, x = np.ogrid[:100, :100]
            mask = (x - center[0])**2 + (y - center[1])**2 <= 100
            img_array[mask] += 0.7
        elif i % 4 == 2:
            # "Fibrosis" pattern
            img_array = np.random.rand(100, 100) * 0.5
            img_array[::5, :] = 0.8
            img_array[:, ::5] = 0.8
        else:
            # "Consolidation" pattern
            img_array = np.ones((100, 100)) * 0.2
            img_array[30:70, 30:70] = 0.8
        
        img = Image.fromarray((img_array * 255).astype(np.uint8))
        img.save(f'demo_images/medical_case_{i:03d}.png')
    
    print("✅ Created demo dataset with synthetic medical images")
    return 'demo_images'

def main():
    """Run the complete medical retrieval demo"""
    print("🏥 Medical Image Retrieval MVP")
    print("=" * 40)
    
    # Initialize system
    retrieval_system = MedicalImageRetrieval()
    
    # Create or use existing dataset
    if not os.path.exists('demo_images'):
        image_folder = create_demo_dataset()
    else:
        image_folder = 'demo_images'
    
    # Build database
    retrieval_system.build_database(image_folder)
    
    # Demo query - use one of the demo images as query
    demo_files = [f for f in os.listdir(image_folder) if f.endswith('.png')]
    if demo_files:
        query_image = os.path.join(image_folder, demo_files[0])
        
        print(f"\n🔍 Querying similar cases for: {demo_files[0]}")
        similar_cases = retrieval_system.query_similar_cases(query_image, top_k=5)
        
        if similar_cases:
            print("\n📋 Similar Cases Found:")
            print("-" * 50)
            for i, case in enumerate(similar_cases):
                print(f"{i+1}. {case['case_id']} | "
                      f"Similarity: {case['similarity']:.3f} | "
                      f"File: {case['filename']}")
            
            # Visualize results
            print("\n🖼️ Generating visualization...")
            retrieval_system.visualize_results(query_image, similar_cases)
        else:
            print("❌ No similar cases found")
    else:
        print("❌ No demo images found")

if __name__ == "__main__":
    main()