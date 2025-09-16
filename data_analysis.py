
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

plt.style.use('seaborn-v0_8')
sns.set_palette("rocket")

class DataAnalyzer:
    def __init__(self):
        """Initialize with maximum efficiency"""
        self.df = None
        print("Data analysis system initialized")
    
    def load_data(self):
        """Load the Iris dataset - classic and reliable"""
        try:
            iris = load_iris()
            self.df = pd.DataFrame(iris.data, columns=iris.feature_names)
            self.df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
            
            # Clean column names by removing spaces and units for easier access
            self.df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
            
            print("Dataset loaded successfully")
            print(f"Shape: {self.df.shape}")
        except Exception as e:
            print(f"Error loading data: {e}")
            # Create sample data as backup
            self.create_sample_data()
    
    def create_sample_data(self):
        """Create sample data if primary load fails"""
        print("Creating sample dataset...")
        np.random.seed(42)
        n_samples = 150
        self.df = pd.DataFrame({
            'sepal_length': np.random.normal(5.8, 0.8, n_samples),
            'sepal_width': np.random.normal(3.0, 0.4, n_samples),
            'petal_length': np.random.normal(3.7, 1.7, n_samples),
            'petal_width': np.random.normal(1.2, 0.8, n_samples),
            'species': np.random.choice(['setosa', 'versicolor', 'virginica'], n_samples)
        })
    
    def explore_data(self):
        """Thorough exploration of the dataset"""
        print("\n" + "="*50)
        print("EXPLORING DATASET")
        print("="*50)
        
        # First look
        print("\n First 5 rows:")
        print(self.df.head())
        
        # Data structure
        print("\n Data types:")
        print(self.df.dtypes)
        
        # Missing values
        print("\n Missing values:")
        print(self.df.isnull().sum())
        
        # Clean data if needed
        if self.df.isnull().sum().sum() > 0:
            print("\n Cleaning data...")
            self.df.dropna(inplace=True)
            print("Missing values removed")
    
    def analyze_data(self):
        """Extract meaningful insights"""
        print("\n" + "="*50)
        print("DATA ANALYSIS")
        print("="*50)
        
        # Basic statistics
        print("\n Basic statistics:")
        print(self.df.describe())
        
        # Group analysis - FIXED: using correct column names
        print("\n Species-wise analysis:")
        species_stats = self.df.groupby('species').agg({
            'sepal_length': ['mean', 'std'],
            'sepal_width': ['mean', 'std'],
            'petal_length': ['mean', 'std'],
            'petal_width': ['mean', 'std']
        })
        print(species_stats)
        
        # Key findings
        print("\n Key findings:")
        max_sepal = self.df.groupby('species')['sepal_length'].mean().idxmax()
        min_petal = self.df.groupby('species')['petal_width'].mean().idxmin()
        print(f"- {max_sepal} has the longest sepals on average")
        print(f"- {min_petal} has the narrowest petals on average")
    
    def visualize_data(self):
        """Create compelling visualizations"""
        print("\n" + "="*50)
        print(" DATA VISUALIZATION")
        print("="*50)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')
        
        # 1. Line chart (trend of measurements by species)
        print("\n Creating line chart...")
        species_means = self.df.groupby('species').mean()
        species_means.T.plot(ax=axes[0, 0], marker='o', linewidth=2.5)
        axes[0, 0].set_title('Average Measurements by Species')
        axes[0, 0].set_ylabel('Centimeters')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Bar chart (comparison across categories)
        print("Creating bar chart...")
        species_means[['sepal_length', 'petal_length']].plot(
            kind='bar', ax=axes[0, 1], alpha=0.8
        )
        axes[0, 1].set_title('Sepal vs Petal Length by Species')
        axes[0, 1].set_ylabel('Centimeters')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Histogram (distribution of a numerical column)
        print(" Creating histogram...")
        axes[1, 0].hist(self.df['sepal_length'], bins=15, alpha=0.7, 
                       color='skyblue', edgecolor='black')
        axes[1, 0].set_title('Distribution of Sepal Length')
        axes[1, 0].set_xlabel('Sepal Length (cm)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Scatter plot (relationship between two numerical columns)
        print(" Creating scatter plot...")
        colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
        for species, color in colors.items():
            species_data = self.df[self.df['species'] == species]
            axes[1, 1].scatter(
                species_data['sepal_length'], 
                species_data['petal_length'],
                alpha=0.7, 
                label=species,
                color=color
            )
        axes[1, 1].set_title('Sepal Length vs Petal Length')
        axes[1, 1].set_xlabel('Sepal Length (cm)')
        axes[1, 1].set_ylabel('Petal Length (cm)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig('iris_analysis.png', dpi=300, bbox_inches='tight')
        print("Visualizations saved as 'iris_analysis.png'")
        
        # Show plots
        plt.show()
    
    def execute_mission(self):
        """Execute the full analysis mission"""
        print("BEGINNING DATA ANALYSIS MISSION")
        print("="*50)
        
        self.load_data()
        self.explore_data()
        self.analyze_data()
        self.visualize_data()
        
        print("\n" + "="*50)
        print("MISSION COMPLETE")
        print("="*50)
        print("Data analyzed and visualized with precision")
        print("Visualizations saved for strategic decision making")

# Execute with Elon-style efficiency
if __name__ == "__main__":
    analyzer = DataAnalyzer()
    analyzer.execute_mission()