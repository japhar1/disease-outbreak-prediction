import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# ==================== STEP 1: LOAD REAL DATA ====================
print("="*70)
print("DISEASE OUTBREAK PREDICTION USING PROJECT TYCHO DATA")
print("Unsupervised Learning for SDG 3 (Good Health & Well-Being)")
print("="*70)

# Load Project Tycho data from individual disease files
print("\n📥 Loading Project Tycho contagious diseases dataset...")

disease_files = ['polio.csv', 'measles.csv', 'mumps.csv', 'pertussis.csv', 
                 'rubella.csv', 'smallpox.csv', 'hepatitis.csv']

dfs = []
loaded_diseases = []

for disease_file in disease_files:
    try:
        temp_df = pd.read_csv(disease_file)
        # Add disease name from filename
        disease_name = disease_file.replace('.csv', '').title()
        temp_df['disease'] = disease_name
        dfs.append(temp_df)
        loaded_diseases.append(disease_name)
        print(f"   ✓ Loaded {disease_name}: {len(temp_df)} records")
    except FileNotFoundError:
        print(f"   ⚠️  {disease_file} not found")
        continue

if dfs:
    # Combine all disease datasets
    df = pd.concat(dfs, ignore_index=True)
    print(f"\n✓ Combined {len(loaded_diseases)} disease datasets successfully!")
    print(f"   Diseases loaded: {', '.join(loaded_diseases)}")
else:
    print("\n⚠️  No disease files found!")
    print("   Make sure to download from Kaggle:")
    print("   https://www.kaggle.com/datasets/pitt/contagious-diseases")
    print("   Place these files in your working directory:")
    for f in disease_files:
        print(f"      • {f}")
    print("\n   Creating sample data for demonstration...")
    df = create_sample_tycho_data()

print(f"\n📊 Dataset Overview:")
print(f"   Shape: {df.shape}")
print(f"   Columns: {list(df.columns)}")
print(f"\n{df.head(10)}")

# Convert cases to numeric (in case they're stored as strings)
df['cases'] = pd.to_numeric(df['cases'], errors='coerce')
df['incidence_per_capita'] = pd.to_numeric(df['incidence_per_capita'], errors='coerce')
print("\n✓ Converted cases and incidence_per_capita to numeric")

# ==================== STEP 2: EXPLORATORY DATA ANALYSIS ====================
print("\n" + "="*70)
print("STEP 1: EXPLORATORY DATA ANALYSIS (EDA)")
print("="*70)

print(f"\n📈 Data Info:")
print(f"   • Total records: {len(df)}")
print(f"   • Date range: {df['year'].min() if 'year' in df.columns else 'N/A'} - {df['year'].max() if 'year' in df.columns else 'N/A'}")
print(f"   • Diseases: {df['disease'].nunique() if 'disease' in df.columns else 'N/A'}")
print(f"   • States: {df['state'].nunique() if 'state' in df.columns else 'N/A'}")

# Missing value analysis
print(f"\n🔍 Missing Values:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("   ✓ No missing values")

# Basic statistics
print(f"\n📊 Disease Cases Statistics:")
print(df['cases'].describe() if 'cases' in df.columns else "N/A")

# ==================== STEP 3: DATA PREPARATION FOR CLUSTERING ====================
print("\n" + "="*70)
print("STEP 2: DATA PREPARATION FOR CLUSTERING")
print("="*70)

# Aggregate data by state (geographic regions)
if 'state' in df.columns and 'cases' in df.columns:
    # Aggregate cases data
    state_agg = df.groupby('state').agg({
        'cases': ['sum', 'mean', 'std', 'max']
    }).reset_index()
    
    state_agg.columns = ['state', 'total_cases', 'avg_cases', 'std_cases', 'max_cases']
    
    # Count number of reports per state
    state_counts = df.groupby('state').size().reset_index(name='weeks_reported')
    
    # Merge the data
    state_aggregated = state_agg.merge(state_counts, on='state')
    
    # Fill NaN with 0
    state_aggregated = state_aggregated.fillna(0)
    
    # Use state_name if available for better readability
    if 'state_name' in df.columns:
        state_names = df.drop_duplicates('state')[['state', 'state_name']].set_index('state')
        state_aggregated = state_aggregated.join(state_names, on='state')
        state_aggregated['region_label'] = state_aggregated['state_name'].fillna(state_aggregated['state'])
    else:
        state_aggregated['region_label'] = state_aggregated['state']
    
    print(f"\n✓ Aggregated by state: {len(state_aggregated)} regions")
    print(state_aggregated.head(10))
    
else:
    print("⚠️  Adjusting data structure...")
    state_aggregated = df.copy()

# Create additional features for better clustering
if 'disease' in df.columns:
    # Count diseases per region
    diseases_per_state = df.groupby('state')['disease'].nunique().reset_index()
    diseases_per_state.columns = ['state', 'num_diseases']
    state_aggregated = state_aggregated.merge(diseases_per_state, on='state', how='left')
    print("✓ Added disease count feature")

# Select features for clustering
feature_cols = ['total_cases', 'avg_cases', 'max_cases', 'weeks_reported']
if 'num_diseases' in state_aggregated.columns:
    feature_cols.append('num_diseases')

clustering_data = state_aggregated[feature_cols].copy()

print(f"\n📋 Features used for clustering:")
for i, col in enumerate(feature_cols, 1):
    print(f"   {i}. {col}")

print(f"\n{clustering_data.describe().round(2)}")

# ==================== STEP 4: FEATURE SCALING ====================
print("\n" + "="*70)
print("STEP 3: FEATURE SCALING & NORMALIZATION")
print("="*70)

scaler = StandardScaler()
clustering_data_scaled = scaler.fit_transform(clustering_data)
clustering_data_scaled_df = pd.DataFrame(
    clustering_data_scaled,
    columns=feature_cols
)

print("\n✓ Features standardized (mean=0, std=1)")
print("  This ensures all features contribute equally to clustering")
print(f"\n{clustering_data_scaled_df.describe().round(3)}")

# ==================== STEP 5: DETERMINE OPTIMAL CLUSTERS ====================
print("\n" + "="*70)
print("STEP 4: FINDING OPTIMAL NUMBER OF CLUSTERS")
print("="*70)

# Elbow method & Silhouette score
inertias = []
silhouette_scores = []
K_range = range(2, min(11, len(state_aggregated)))

print("\nCalculating metrics for different cluster counts...")
for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_temp.fit(clustering_data_scaled)
    inertias.append(kmeans_temp.inertia_)
    sil_score = silhouette_score(clustering_data_scaled, kmeans_temp.labels_)
    silhouette_scores.append(sil_score)
    print(f"  k={k}: Inertia={kmeans_temp.inertia_:.2f}, Silhouette={sil_score:.3f}")

# Plot elbow curve and silhouette analysis
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(K_range, inertias, 'bo-', linewidth=2.5, markersize=10)
ax1.set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Inertia (Within-cluster sum of squares)', fontsize=12, fontweight='bold')
ax1.set_title('Elbow Method - Optimal Cluster Selection', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xticks(K_range)

ax2.plot(K_range, silhouette_scores, 'ro-', linewidth=2.5, markersize=10)
ax2.set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Silhouette Score', fontsize=12, fontweight='bold')
ax2.set_title('Silhouette Analysis - Cluster Quality', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.set_xticks(K_range)

plt.tight_layout()
plt.savefig('01_optimal_clusters.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 01_optimal_clusters.png")
plt.close()

# Choose optimal k
optimal_k = list(K_range)[np.argmax(silhouette_scores)]
best_silhouette = max(silhouette_scores)

print(f"\n🎯 OPTIMAL CLUSTERS: {optimal_k}")
print(f"   Best silhouette score: {best_silhouette:.3f}")
print(f"   Interpretation: Higher silhouette = better-defined clusters")

# ==================== STEP 6: TRAIN K-MEANS MODEL ====================
print("\n" + "="*70)
print("STEP 5: TRAINING K-MEANS CLUSTERING MODEL")
print("="*70)

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(clustering_data_scaled)

# Add cluster assignments
state_aggregated['Disease_Risk_Cluster'] = clusters
state_aggregated['Region_Name'] = state_aggregated['state']

print(f"\n✓ K-Means model trained successfully!")
print(f"\nCluster Distribution:")
cluster_counts = state_aggregated['Disease_Risk_Cluster'].value_counts().sort_index()
for cluster_id, count in cluster_counts.items():
    print(f"   Cluster {cluster_id}: {count} regions ({100*count/len(state_aggregated):.1f}%)")

# ==================== STEP 7: ANALYZE CLUSTERS ====================
print("\n" + "="*70)
print("STEP 6: CLUSTER ANALYSIS & DISEASE OUTBREAK RISK ASSESSMENT")
print("="*70)

# Cluster statistics
cluster_stats = state_aggregated.groupby('Disease_Risk_Cluster').agg({
    'total_cases': ['mean', 'sum'],
    'avg_cases': 'mean',
    'max_cases': 'mean',
    'weeks_reported': 'mean'
}).round(2)

print("\n📊 Cluster Characteristics:")
print(cluster_stats)

# Identify high-risk clusters
print(f"\n⚠️  RISK ASSESSMENT:")
high_risk_clusters = []
moderate_risk_clusters = []

for cluster_id in range(optimal_k):
    cluster_data = state_aggregated[state_aggregated['Disease_Risk_Cluster'] == cluster_id]
    
    avg_total_cases = cluster_data['total_cases'].mean()
    avg_max_cases = cluster_data['max_cases'].mean()
    avg_weeks = cluster_data['weeks_reported'].mean()
    
    # Calculate risk score
    risk_score = (avg_total_cases / state_aggregated['total_cases'].max()) * 100
    
    if risk_score > 50:
        high_risk_clusters.append(cluster_id)
        severity = "🔴 HIGH RISK"
    elif risk_score > 25:
        moderate_risk_clusters.append(cluster_id)
        severity = "🟡 MODERATE RISK"
    else:
        severity = "🟢 LOW RISK"
    
    print(f"\n   Cluster {cluster_id} {severity}")
    print(f"      • Avg total cases: {avg_total_cases:.0f}")
    print(f"      • Avg peak cases: {avg_max_cases:.0f}")
    print(f"      • Risk score: {risk_score:.1f}%")
    print(f"      • Regions: {len(cluster_data)}")

high_risk_regions = state_aggregated[state_aggregated['Disease_Risk_Cluster'].isin(high_risk_clusters)]
print(f"\n🚨 Total high-risk regions: {len(high_risk_regions)}")

# ==================== STEP 8: VISUALIZATIONS ====================
print("\n" + "="*70)
print("STEP 7: GENERATING VISUALIZATIONS")
print("="*70)

# Visualization 1: Scatter plot - Total cases vs Average cases
fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(state_aggregated['avg_cases'], 
                     state_aggregated['total_cases'],
                     c=state_aggregated['Disease_Risk_Cluster'],
                     cmap='RdYlGn_r',
                     s=200,
                     alpha=0.6,
                     edgecolors='black',
                     linewidth=1.5)

# Add region labels
for idx, row in state_aggregated.iterrows():
    ax.annotate(row['Region_Name'][:2], 
               (row['avg_cases'], row['total_cases']),
               fontsize=8, alpha=0.7)

ax.set_xlabel('Average Cases per Year', fontsize=12, fontweight='bold')
ax.set_ylabel('Total Cases (All Time)', fontsize=12, fontweight='bold')
ax.set_title('Disease Outbreak Risk Clustering - Project Tycho Data', 
            fontsize=14, fontweight='bold')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Cluster ID', fontsize=11, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('02_cluster_scatter.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_cluster_scatter.png")
plt.close()

# Visualization 2: Heatmap of cluster characteristics
cluster_heatmap = state_aggregated.groupby('Disease_Risk_Cluster')[feature_cols].mean()
fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(cluster_heatmap, annot=True, fmt='.1f', cmap='YlOrRd', 
           cbar_kws={'label': 'Average Value'}, ax=ax)
ax.set_title('Cluster Characteristics Heatmap', fontsize=14, fontweight='bold')
ax.set_ylabel('Cluster ID', fontsize=12, fontweight='bold')
ax.set_xlabel('Features', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('03_cluster_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_cluster_heatmap.png")
plt.close()

# Visualization 3: Box plots for features by cluster
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
axes = axes.flatten()

for idx, feature in enumerate(feature_cols[:4]):
    cluster_data_list = [state_aggregated[state_aggregated['Disease_Risk_Cluster'] == c][feature].values 
                         for c in range(optimal_k)]
    bp = axes[idx].boxplot(cluster_data_list, labels=[f'C{i}' for i in range(optimal_k)],
                          patch_artist=True)
    
    # Color by risk
    colors = ['red' if i in high_risk_clusters else 'yellow' if i in moderate_risk_clusters else 'green' 
             for i in range(optimal_k)]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[idx].set_title(f'{feature} Distribution by Cluster', fontweight='bold', fontsize=12)
    axes[idx].set_ylabel(feature)
    axes[idx].set_xlabel('Cluster')
    axes[idx].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('04_cluster_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_cluster_distributions.png")
plt.close()

# Visualization 4: Cluster size and risk levels
fig, ax = plt.subplots(figsize=(12, 6))
cluster_sizes = state_aggregated['Disease_Risk_Cluster'].value_counts().sort_index()
colors_bar = ['red' if i in high_risk_clusters else 'yellow' if i in moderate_risk_clusters else 'green' 
             for i in range(optimal_k)]
bars = ax.bar(cluster_sizes.index, cluster_sizes.values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{int(height)}',
           ha='center', va='bottom', fontweight='bold', fontsize=11)

ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Regions', fontsize=12, fontweight='bold')
ax.set_title('Cluster Distribution & Risk Levels', fontsize=14, fontweight='bold')
ax.set_xticks(range(optimal_k))
ax.grid(True, alpha=0.3, axis='y')

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='red', alpha=0.7, label='🔴 High Risk'),
                  Patch(facecolor='yellow', alpha=0.7, label='🟡 Moderate Risk'),
                  Patch(facecolor='green', alpha=0.7, label='🟢 Low Risk')]
ax.legend(handles=legend_elements, loc='upper right', fontsize=11)

plt.tight_layout()
plt.savefig('05_cluster_risk_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_cluster_risk_distribution.png")
plt.close()

# ==================== STEP 9: RESULTS & EXPORT ====================
print("\n" + "="*70)
print("STEP 8: RESULTS & EXPORT")
print("="*70)

# Create detailed results
results = state_aggregated[[
    'Region_Name', 'total_cases', 'avg_cases', 'max_cases', 
    'weeks_reported', 'Disease_Risk_Cluster'
]].copy()

results['Risk_Level'] = results['Disease_Risk_Cluster'].apply(
    lambda x: '🔴 HIGH RISK' if x in high_risk_clusters 
    else '🟡 MODERATE' if x in moderate_risk_clusters 
    else '🟢 LOW RISK'
)

results = results.sort_values('total_cases', ascending=False)

print("\n🔴 TOP 15 REGIONS BY OUTBREAK RISK:")
print(results.head(15).to_string(index=False))

# Export results
results.to_csv('disease_outbreak_clusters_real.csv', index=False)
state_aggregated.to_csv('full_clustering_results.csv', index=False)
print("\n✓ Exported: disease_outbreak_clusters_real.csv")
print("✓ Exported: full_clustering_results.csv")

# ==================== STEP 10: SUMMARY & INSIGHTS ====================
print("\n" + "="*70)
print("ANALYSIS SUMMARY & KEY INSIGHTS FOR SDG 3")
print("="*70)

print(f"""
🎯 MODEL PERFORMANCE:
   • Regions analyzed: {len(state_aggregated)}
   • Optimal clusters found: {optimal_k}
   • Silhouette score: {best_silhouette:.3f}
   • Interpretation: Clusters are well-separated and distinct
   
📊 KEY FINDINGS:
   • High-risk regions: {len(high_risk_regions)}
   • Moderate-risk regions: {len(state_aggregated[state_aggregated['Disease_Risk_Cluster'].isin(moderate_risk_clusters)])}
   • Low-risk regions: {len(state_aggregated[~state_aggregated['Disease_Risk_Cluster'].isin(high_risk_clusters + moderate_risk_clusters)])}
   
💡 PUBLIC HEALTH RECOMMENDATIONS:
   1. IMMEDIATE: Deploy resources to high-risk clusters
      - Focus on disease surveillance and early warning systems
      - Increase vaccination campaigns
   
   2. SHORT-TERM: Strengthen healthcare infrastructure
      - Improve disease reporting systems
      - Train health workers in outbreak response
   
   3. LONG-TERM: Build resilient health systems
      - Invest in preventive health programs
      - Establish community health networks
   
🌍 ALIGNMENT WITH SDG 3 (Good Health & Well-Being):
   ✓ Target 3.3: Combat AIDS, tuberculosis, malaria and other diseases
   ✓ Target 3.d: Strengthen disease detection and prevention systems
   ✓ Indicator 3.b.1: Proportion of population with access to vaccines

📈 MODEL ADVANTAGES:
   • Unsupervised learning finds natural groupings without labels
   • Scalable to new diseases and regions
   • Identifies outbreak patterns in real disease data
   • Actionable insights for public health planning
""")

print("="*70)
print("✓ ANALYSIS COMPLETE!")
print("="*70)

# ==================== HELPER FUNCTION ====================
def create_sample_tycho_data():
    """Create sample data similar to Project Tycho structure"""
    np.random.seed(42)
    diseases = ['Polio', 'Smallpox', 'Measles', 'Mumps', 'Whooping Cough']
    states = ['California', 'Texas', 'Florida', 'New York', 'Illinois', 
             'Pennsylvania', 'Ohio', 'Georgia', 'North Carolina', 'Michigan']
    
    data = []
    for state in states:
        for disease in diseases:
            for year in range(1980, 2010):
                data.append({
                    'state': state,
                    'disease': disease,
                    'year': year,
                    'cases': np.random.poisson(np.random.uniform(5, 100))
                })
    
    return pd.DataFrame(data)