Unemployment in India — Time Series Analysis


Project Overview

The script:

Reads a CSV dataset containing unemployment data (dates and percentages).
Automatically identifies date and unemployment columns.
Cleans and standardizes the data (e.g., handling “%”, missing values, etc.).
Generates multiple visualizations to show unemployment trends.
Performs statistical tests (t-test) comparing pre- and during-COVID unemployment levels.
Exports cleaned datasets and analytical results to an output folder.

Libraries Used

pandas — data manipulation
numpy — numerical operations
matplotlib & seaborn — data visualization
statsmodels — seasonal decomposition
scipy.stats — t-tests for statistical comparison
pathlib & os — file path handling

Input and Output
 Input:
CSV file containing unemployment data
Example: Unemployment in India.csv

  Output Folder (outputs\)

Generated automatically. It contains:
cleaned_unemployment_data.csv — processed dataset
time_series_unemployment.png — unemployment % over time
monthly_boxplot_unemployment.png — monthly distribution
yearly_avg_unemployment.png — yearly average unemployment
seasonal_decomposition.png — decomposed time series (trend, seasonality, residual)
pre_during_violin.png — pre vs during COVID unemployment comparison
monthly_seasonality.csv — monthly unemployment stats
summary.txt — textual summary of findings

Key Features

Automatic column detection (date and unemployment %)
Rolling mean smoothing for short- and long-term trends
Pre-, during-, and post-COVID mean unemployment comparison
Statistical t-test between pre- and during-COVID unemployment rates
Seasonal decomposition and visualization
Easy export of cleaned data and charts