import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_label_distribution(file_path):
    # Read the data
    df = pd.read_csv(file_path, names=['path', 'text', 'label'])
    
    # Calculate label distribution
    label_counts = df['label'].value_counts()
    total_samples = len(df)
    
    # Print statistics
    print("\nLabel Distribution Statistics:")
    print("-" * 30)
    print(f"Total samples: {total_samples}")
    print("\nLabel counts:")
    for label, count in label_counts.items():
        percentage = (count / total_samples) * 100
        print(f"Label {label}: {count} samples ({percentage:.2f}%)")
    
    # Create a bar plot
    plt.figure(figsize=(8, 6))
    sns.barplot(x=label_counts.index, y=label_counts.values)
    plt.title('Label Distribution')
    plt.xlabel('Label')
    plt.ylabel('Count')
    
    # Add count labels on top of bars
    for i, count in enumerate(label_counts.values):
        plt.text(i, count, str(count), ha='center', va='bottom')
    
    # Save the plot
    plt.savefig('label_distribution.png')
    plt.close()
    
    print("\nPlot has been saved as 'label_distribution.png'")

if __name__ == "__main__":
    # Use val.csv from the data directory
    data_file = "data/val.csv"
    analyze_label_distribution(data_file) 