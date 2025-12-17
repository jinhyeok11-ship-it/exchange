# -*- coding: utf-8 -*-
import numpy as np
import DBHelper_AC as dbh
import pandas as pd
import ac_preprocess_util as prep

def calculate(series):
    
    var_name = series.name
    
    """#####################################################
    1. Bolinger Band
    """
    
    ##### Calculate the moving average of the data #####
    window = 20
    rolling_mean = series.rolling(window=window).mean()

    #### Calculate the standard deviation of the data ####
    std = series.rolling(window=window).std()

    #### Calculate the upper and lower Bollinger Bands ####
    upper_band = (rolling_mean + 2 * std).dropna()
    lower_band = (rolling_mean - 2 * std).dropna()
    rolling_mean = rolling_mean.dropna()
    BB = (rolling_mean, upper_band, lower_band)
    upper_band = pd.Series(upper_band, index = upper_band.index, name='upper_band_{}'.format(var_name))
    lower_band = pd.Series(lower_band, index = lower_band.index, name='lower_band_{}'.format(var_name))
    rolling_mean = pd.Series(rolling_mean, index = rolling_mean.index, name='rolling_mean_{}'.format(var_name))
    
    """######################################################
    2. RoC
    """
    
    # RoC #
    
    #### Calculate the daily returns of the close price ####
    # pct_chg = series.pct_change()

    #### Calculate the Rate of Change (RoC) ####
    # RoC = (pct_chg.rolling(window=window).mean() * 100).dropna()
    # RoC = pd.Series(RoC, index = RoC.index, name='RoC_{}'.format(var_name))
    
    
    """######################################################
    3. MDD
    """
    
    cumulative_returns = (series / series[0]) - 1

    # Calculate the maximum cumulative return so far
    cumulative_returns_max = cumulative_returns.cummax()

    # Calculate the Maximum Drawdown (MDD)
    MDD = (cumulative_returns - cumulative_returns_max).dropna()
    MDD = pd.Series(MDD, index = MDD.index, name='MDD_{}'.format(var_name))
    
    """######################################################
    4. Slope
    """
    
    # Calculate the slope of the time series over a 20-day interval for each day in the data set
    #slopes = []
    #for i in range(len(series) - 20):
    #    x = np.array(range(20))
    #    y = np.array(series[i:i+20])
    #    slope, _ = np.polyfit(x, y, 1)
    #    slopes.append(slope)
    #
    #slopes = pd.Series(slopes, index=series.index[20:], name='slopes_{}'.format(var_name))
    
    """######################################################
    5. MACD Oscilator
    """
    
    # Calculate the 26-day exponential moving average (EMA)
    ema_26 = series.ewm(span=26).mean()

    # Calculate the 12-day exponential moving average (EMA)
    ema_12 = series.ewm(span=12).mean()

    # Calculate the MACD line
    macd_line = (ema_12 - ema_26).dropna()
    macd_line = pd.Series(macd_line, index=macd_line.index, name='macd_line_{}'.format(var_name))

    # Calculate the 9-day exponential moving average of the MACD line
    signal_line = macd_line.ewm(span=9).mean().dropna()
    signal_line = pd.Series(signal_line, index=signal_line.index, name='signal_line_{}'.format(var_name))
    
    
    return rolling_mean, upper_band, lower_band, MDD, macd_line, signal_line

def rule(e):
    res = 'upper_band' not in e \
    and 'lower_band' not in e \
    and 'BOK$731Y001$0000021$D' not in e \
    and 'BOK$731Y003$0000003$D' not in e \
    and 'USDKRW' not in e \
    and 'BOK$731Y003$0000001$D' not in e \
    and 'BOK$731Y001$0000001$D' not in e \
    
    return res

def corr_df_calc(time_series_data, cols, length, date_start, date_end, idx):
    
    """
    1. Time Series Data  <-- 전체 시계열 데이터 프레임   
    2. Columns           <-- 어떤 변수들을 넣을 것인가   
    3. Length            <-- 살펴보고자 하는 총 기간 길이
    4. date_start        <-- 시작 날짜
    5. date_end          <-- 끝 날짜
    6. idx               <-- 기준 인덱스
    
    """
    
    new_corr_df = pd.DataFrame()
    
    """if idx == -6:
        TARGET = 'USDKRW'
    elif idx == -4:
        #TARGET = 'USDKRW_ROC'
        TARGET = 'USDKRW'
    elif idx == -3:
        TARGET = 'USDKRW_MDD'
    elif idx == -2:
        TARGET = 'USDKRW_SLP'
    elif idx == -1:
        TARGET = 'USDKRW_MACD'
    else:
        raise Exception('Invalid Error raised: the input argument [idx] is invalid')"""
    
    TARGET = 'USDKRW'

    for window in tqdm(range(1, 81)):
        df = time_series_data[cols].loc[date_start:date_end]
        df = df.iloc[-length-window:].copy()
        
        df[TARGET] = df[TARGET].shift(-1*window)
        
        
        df = df.iloc[:len(df)-window]

        # Convert the dataframe to a numpy array
        x = df.to_numpy()

        # Define the variables for calculation
        #x = data[:, :-1]
        #y = data[:, -1]
        n = x.shape[0]

        # Calculate the mean and standard deviation for each variable
        x_mean = np.mean(x, axis=0)
        x_std = np.std(x, axis=0)
        #y_mean = np.mean(y)
        #y_std = np.std(y)

        # Calculate the correlation matrix between all variables and y using numexpr
        ne.set_num_threads(ne.detect_number_of_cores())
        corr_matrix = np.zeros((x.shape[1], x.shape[1]))


        for i in range(x.shape[1]):
            i = idx
            x_i_mean = x_mean[i]
            x_i_std = x_std[i]
            for j in range(i, x.shape[1]):
                x_j_mean = x_mean[j]
                x_j_std = x_std[j]
                x_i = x[:, i]
                x_j = x[:, j]
                corr_num = ne.evaluate('(x_i - x_i_mean) * (x_j - x_j_mean)', {'x_i_mean': x_i_mean, 'x_j_mean': x_j_mean, 'x_i': x_i, 'x_j': x_j})
                corr = np.sum(corr_num) / (n - 1) / (x_i_std * x_j_std)
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr
            if i % 100 == 0:
                print(i)
            break;
        # Extract the correlation values for each variable with y
        corr_values = corr_matrix[:, idx]

        # Print the correlation values for each variable
        new_corr_df = new_corr_df.append(pd.DataFrame(corr_values).T)
    
    new_corr_df.index = [f'Corr_{i}' for i in range(1, 81)]
    new_corr_df.columns = time_series_data.columns
    new_corr_df = new_corr_df.T
    return new_corr_df

#3sigma 기준으로 자름
def anomy_replace(df):
    
    # 원리 : MAX,MIN과 두 번쨰 MAX,MIN 의 차이가, Median과 두 번쨰 MAX,MIN 의 차이보다 큰경우 
    # anomy 변수로 채택하고
    # 기존 MAX, MIN를 두번째 MAX,MIN으로대체
    
    temp_df = df.copy()
    temp_df_ext_y = temp_df[[x for x in temp_df.columns if x not in ['y', 'ds', 'USDKRW']]]
    
    temp_summary = temp_df_ext_y.apply(lambda x : np.percentile(x,[0,0.27,50,99.73,100], interpolation = 'nearest')).transpose()# 3sigma 기준
    temp_summary.columns = ['MIN', '2nd_MIN','MEDIAN','2nd_MAX', 'MAX']
    temp_summary['MIN_diff']= temp_summary['2nd_MIN'] - temp_summary['MIN']
    temp_summary['MAX_diff']= temp_summary['MAX'] - temp_summary['2nd_MAX'] 
    temp_summary['Median_MAX_diff']= temp_summary['2nd_MAX'] - temp_summary['MEDIAN']
    temp_summary['Median_MIN_diff']= temp_summary['MEDIAN'] - temp_summary['2nd_MIN']
    filter_ = (temp_summary['MIN_diff'] > temp_summary['Median_MIN_diff']) | (temp_summary['MAX_diff'] > temp_summary['Median_MAX_diff'])
    anomy_var_list = temp_summary.loc[filter_].index.tolist()
    temp_df[anomy_var_list] = np.clip(temp_df[anomy_var_list], temp_summary.loc[anomy_var_list, '2nd_MIN'].values, temp_summary.loc[anomy_var_list, '2nd_MAX'].values)
    
    return temp_df
    #return len(anomy_var_list)

def estimate(data):
    return np.std(data)

def sampling(series):
    samp_lst = []
    #series = series.rolling(20).var().dropna()
    for i in range(500):
        samp = np.random.choice(series.values, size=len(series), replace=True)
        be = estimate(samp)
        samp_lst.append(be)
    return samp_lst

def sampling_2(series, sampling_size):
    samp_lst = []
    #series = series.rolling(20).var().dropna()
    for i in range(sampling_size):
        samp = np.random.choice(series.values, size=len(series), replace=True)
        be = np.mean(samp)
        samp_lst.append(be)
    return samp_lst

def assess_model(result, correct, cmb_flag = 0):
    target = dbh.select_data('TARGET', 1)
    target.set_index('DATE',inplace = True)
    target = pd.DataFrame(target.loc[:,'USDKRW'])
    
    result = result[result.CORRECT_YN == correct]
    result['key'] = result['PRED_DATE'] + result['PRED_TARGET_POINT'] + result['PRED_TARGET_DATE']
    result.drop_duplicates('key', keep = 'last', inplace = True)
    result_m1 = result[result.PRED_TARGET_POINT == 'M+1']
    result_m4 = result[result.PRED_TARGET_POINT == 'M+4']
    if cmb_flag == 1:
        result_m4 = result.copy()
        
    stair_m1 = prep.make_stair(result_m1)
    stair_m4 = prep.make_stair(result_m4)
    accr_m1 = prep.get_daily_accr(stair_m1,target)
    accr_m4 = prep.get_daily_accr(stair_m4,target)
    dir_m1 = prep.get_dir_accr(stair_m1,target)
    dir_m4 = prep.get_dir_accr(stair_m4,target)
    
    return accr_m1, accr_m4, dir_m1, dir_m4, stair_m1, stair_m4

# Define a function to compute the statistic of interest
def compute_statistic(df_set, weights):
    # Here we compute the weighted mean of the data, but you could replace this with any other statistic you're interested in    
    rslt = np.dot(weights, df_set) / np.sum(weights)
    return rslt

def Bayesian_bootstrap (df_set, n_samples = 1000, ci = 0.99):
    bootstrap_samples = []
    for i in range(n_samples):
        np.random.seed(i)
        # Sample weights from the Dirichlet distribution
        weights = dirichlet(np.ones(len(df_set))).rvs()[0]
        
        # Generate a bootstrap sample using the weights
        bootstrap_sample = np.random.choice(df_set, size=len(df_set), replace=True, p=weights)
        
        # Compute the statistic of interest on the bootstrap sample
        bootstrap_statistic = compute_statistic(bootstrap_sample, weights)
        
        # Store the bootstrap statistic
        bootstrap_samples.append(bootstrap_statistic)
        
    # Compute the 95% credible interval
    credible_interval = np.percentile(bootstrap_samples, [(1-ci) * 50, (1+ci) * 50])
    bootstrap_mean = np.mean(bootstrap_samples)
    bootstrap_std = np.std(bootstrap_samples)
    return bootstrap_mean, bootstrap_std, credible_interval
