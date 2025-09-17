import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# --- 1. Synthetic Data Generation ---
# Set random seed for reproducibility
np.random.seed(42)
# Generate synthetic data for bus routes and passenger density
num_routes = 5
num_days = 30
data = {
    'Route': np.repeat(np.arange(1, num_routes + 1), num_days),
    'Date': pd.to_datetime(['2024-03-01'] * num_days * num_routes) + pd.to_timedelta(np.tile(np.arange(num_days), num_routes), unit='D'),
    'Time': np.random.choice(['Morning', 'Afternoon', 'Evening'], size=num_routes * num_days),
    'PassengerDensity': np.random.randint(10, 100, size=num_routes * num_days)
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Preparation (Not strictly necessary for synthetic data, but good practice) ---
# Check for missing values (unlikely in synthetic data, but good practice)
print("Missing values check:")
print(df.isnull().sum())
# --- 3. Analysis ---
# Calculate average passenger density per route and time of day
average_density = df.groupby(['Route', 'Time'])['PassengerDensity'].mean().unstack()
print("\nAverage Passenger Density per Route and Time:")
print(average_density)
# --- 4. Visualization ---
average_density.plot(kind='bar', figsize=(10, 6))
plt.title('Average Passenger Density by Route and Time of Day')
plt.xlabel('Bus Route')
plt.ylabel('Average Passenger Density')
plt.xticks(rotation=0)
plt.legend(title='Time of Day')
plt.tight_layout()
# Save the plot to a file
output_filename = 'passenger_density.png'
plt.savefig(output_filename)
print(f"\nPlot saved to {output_filename}")
#Further analysis could involve time series forecasting to predict future passenger density.  This example focuses on descriptive statistics and visualization.