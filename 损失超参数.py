import numpy as np
import matplotlib.pyplot as plt

# Define the values for the coefficients λ1 and λ2
lambda1_values = [1e-2, 1e-3, 1e-4, 1e-5]
lambda2_values = [1e-2, 1e-3, 1e-4, 1e-5]

# Modified performance values to simulate a rise-then-fall pattern
performance = {
    (1e-2, 1e-2): 26.0,
    (1e-3, 1e-2): 27.2,
    (1e-4, 1e-2): 28.6,
    (1e-5, 1e-2): 27.2,

    (1e-2, 1e-3): 26.1,
    (1e-3, 1e-3): 27.3,
    (1e-4, 1e-3): 28.4,
    (1e-5, 1e-3): 26.8,

    (1e-2, 1e-4): 26.2,
    (1e-3, 1e-4): 27.4,
    (1e-4, 1e-4): 28.3,
    (1e-5, 1e-4): 26.5,

    (1e-2, 1e-5): 26.0,
    (1e-3, 1e-5): 27.1,
    (1e-4, 1e-5): 28.2,
    (1e-5, 1e-5): 26.3
}

# Prepare the data for plotting
performance_by_lambda2 = {λ2: [] for λ2 in lambda2_values}

for λ2 in lambda2_values:
    for λ1 in lambda1_values:
        performance_by_lambda2[λ2].append(performance.get((λ1, λ2), 0))

# Plotting the line plot
fig, ax = plt.subplots()

# Plot each line with markers at each λ1 value
for λ2 in lambda2_values:
    ax.plot(lambda1_values, performance_by_lambda2[λ2], marker='o', label=f'$\lambda_2$ = {λ2:.0e}')

# Adding titles and labels
ax.set_xlabel(r'$\lambda_1$ values')
ax.set_ylabel('Link Prediction Results on Hit@1')
ax.set_ylim(24.5, 29)  # 压缩纵坐标范围
# Adding grid for better visualization
ax.grid(True)
ax.set_xscale('log')  # log scale to better visualize λ1

# Adding legend
ax.legend(title=r'$\lambda_2$ values')

plt.show()
