# SDC_486L
Predicting NHL Players' Salaries

This project tried to predict a player's salary using variables including games played, goals, assists, points, draft year, draft round, and overall pick.
I used the following libraries:
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from IPython.display import display, Markdown

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

I got my data from https://www.kaggle.com/datasets/camnugent/predict-nhl-player-salaries/data.

I used 80 percent for training and 20 percent for testing
