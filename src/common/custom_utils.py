# -*- coding: utf-8 -*-
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.6.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# +
import json
import os
import numpy as np
import pandas as pd
import pickle

from multiprocessing import Pool
import multiprocessing as mp
import time
import os
import tqdm
from itertools import chain


def to_json(data:dict,directory:str):
    # Save the dictionary to a JSON file
    with open(directory, "w") as json_file:
        json.dump(data, json_file)
    print(f'Dictionary saved at {directory}')
    
def open_json(directory:str):
    # Read the JSON file and load it into a dictionary
    with open(directory, "r") as json_file:
        data = json.load(json_file)
    return data

def to_txt(text_string:str,directory:str):
    # Open the text file in write mode and write the string
    with open(directory, "w") as text_file:
        text_file.write(text_string)
    print(f'Text string saved at {directory}')
    
    
def make_directory(target_directory:str,new_directory_name:str):
    if new_directory_name in os.listdir(target_directory):
        print('Directory already in target')
    else:
        os.mkdir(os.path.join(target_directory,new_directory_name))
        print(f'{new_directory_name} created under {target_directory}')
    return os.path.join(target_directory,new_directory_name)


def cohens_d(group1, group2):
    """
    Calculate Cohen's d effect size for two groups.

    Parameters:
    - group1: NumPy array or list of data for the first group.
    - group2: NumPy array or list of data for the second group.

    Returns:
    - Cohen's d effect size.
    """
    # Calculate the means of the two groups
    mean1 = np.mean(group1)
    mean2 = np.mean(group2)

    # Calculate the pooled standard deviation
    n1 = len(group1)
    n2 = len(group2)
    std1 = np.std(group1, ddof=1)  # Use ddof=1 for sample standard deviation
    std2 = np.std(group2, ddof=1)

    pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))

    # Calculate Cohen's d
    cohen_d = (mean1 - mean2) / pooled_std

    return cohen_d

def subtract_business_days(start_date, num_days):
    """
    Subtract a specified number of business days from a given start date.
    
    Parameters:
    - start_date: A pandas Timestamp representing the starting date.
    - num_days: The number of business days to subtract.
    
    Returns:
    - The resulting date after subtracting the specified business days.
    """
    # Example usage:
    # start_date = pd.Timestamp("2023-09-25")  # Monday
    # num_days_to_subtract = 10
    # result_date = subtract_business_days(start_date, num_days_to_subtract)
    # print(result_date)
    weekdays = np.array([0, 1, 2, 3, 4])  # Monday to Friday
    start_date = pd.Timestamp(start_date)

    # Calculate the number of weeks and days to subtract
    weeks_to_subtract = num_days // 5
    remaining_days = num_days % 5  # Remaining days to subtract

    # Initialize the result date
    result_date = start_date

    # Subtract full weeks
    if weeks_to_subtract > 0:
        result_date -= pd.DateOffset(weeks=weeks_to_subtract)

    # Subtract remaining days while skipping weekends
    for _ in range(remaining_days):
        result_date -= pd.DateOffset(days=1)
        while result_date.dayofweek not in weekdays:
            result_date -= pd.DateOffset(days=1)

    return result_date

def write_pickle(data, file_path):
    """
    Write data to a pickle file in the specified directory.

    Args:
        data: The data to be pickled.
        directory: The directory where the pickle file will be saved.
    """
    # Write the data to the pickle file
    with open(file_path, "wb") as file:
        pickle.dump(data, file)
    print(f"Data has been pickled and saved as {file_path}")
    
def read_pickle(file_path):
    """
    Read data from a pickle file.

    Args:
        file_path (str): The path to the pickle file.

    Returns:
        The deserialized data.
    """
    try:
        with open(file_path, "rb") as file:
            loaded_data = pickle.load(file)
        return loaded_data
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    except Exception as e:
        print(f"An error occurred while reading the pickle file: {e}")
        return None


def msg_wrapper(text:str):
    wrapper=''.join(['/' for i in text])
    str_join='\n'.join(['\n',wrapper,text,wrapper,'\n'])
    return str_join
    
def multiprocess_func(func, itertable):   
    p = Pool(2)
    
    try:
        start = time.time()
        ret = p.map(func,itertable)
        delta_t = time.time() - start
        print("Time :",delta_t)
        p.close()
        p.join()
        return ret
    except: #Raise로 변경
        p.close()
        p.join()
        print('Error')
        return none
