Lifestyle Factors and Cognitive Performance

Sahana Ganesan | CSE 163 AB | Autumn 2026

Overview

I analyzed the relationships between age, sleep duration, physical activity, and cognitive performance in adults aged 60 and older. I then compared different predictive models to determine which variables were most useful for predicting cognitive scores and whether model performance differed across age groups.

Required Libraries

I used Python 3 along with pandas, matplotlib, scikit-learn, and SciPy to analyze the data, create visualizations, conduct statistical tests, and build predictive models. These libraries can be installed in the terminal using python3 -m pip install pandas matplotlib scikit-learn scipy

Dataset Setup

Four datasets were used from the NHANES 2013–2014 database on the CDC website: CFQ_H.xpt (cognitive functioning), SLQ_H.xpt (sleep), PAQ_H.xpt (physical activity), and DEMO_H.xpt (demographic information). All four datasets are already included in the cse_163_project folder alongside the Python scripts, so no additional data downloads are necessary.

File Descriptions

eda.py

Combines and cleans the four datasets. I used this file for the exploratory portion of my analysis, which involved generating descriptive statistics, calculating correlations, and producing visualizations. It also checks for potential outliers and duplicate participant IDs. I conducted statistical significance tests using SciPy.

modeling.py

Contains the code used to build and evaluate three predictive models: a baseline model, linear regression, and random forest. This file also examines feature importance and compares different combinations of predictors. I used five-fold cross-validation to further evaluate model performance and examined prediction errors across different age groups.

test_eda.py

Tests the data-cleaning and model evaluation functions using smaller datasets with known expected outputs.

Running the Project

Download or clone the GitHub repository and navigate to the cse_163_project folder. After installing the required libraries, run python3 eda.py followed by python3 modeling.py in the terminal.

The numerical results from my analysis are displayed in the terminal, and the graphs are saved as PNG files in the project directory. I used a fixed random seed of 42 throughout the modeling portion so that my results could be reproduced.

Testing

The tests can be run using python3 test_eda.py. If all tests pass, the message "All tests passed!" will appear in the terminal.

I also checked my code for style errors using flake8. This can be installed using python3 -m pip install flake8 and run using python3 -m flake8 eda.py modeling.py test_eda.py.
