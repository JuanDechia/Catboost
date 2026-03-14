import pandas as pd
import matplotlib.pyplot as plt


input_file = 'Data/GBPUSD_H4_32000.csv'
df = pd.read_csv(input_file, delimiter=',')
df = df.iloc[14400:]  
target = "CURRENT"
df[target].fillna(0, inplace=True)
df["TARGET"] = df[target].shift(-1)
# Replace missing values with a default value (e.g., 0)
df['TARGET'].fillna(0, inplace=True)
df['TARGET'] = df['TARGET'].astype(int)

   
# Assuming df is your DataFrame and 'target' is your target column
class_counts = df['TARGET'].value_counts()
print(class_counts)

plt.figure(figsize=(10,6))
class_counts.plot(kind='bar')
plt.title('Class Distribution')
plt.xlabel('Class')
plt.ylabel('Count')
plt.show()