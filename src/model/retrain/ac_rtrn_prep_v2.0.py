# -*- coding: utf-8 -*-
import pandas as pd
from datetime import datetime
import ast
import dlp
import time
import re
import glob
import os
import pickle
import numpy as np
import math
from tabulate import tabulate

import multiprocessing

# for bootstrap
from scipy import stats
from scipy.stats import dirichlet

# Feature engineering
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score

from tqdm import tqdm
from pycaret.regression import *
from pycaret.regression import setup as setup_regres

# Feature engineering
from prophet import Prophet
import pygam
from pygam import LinearGAM
import statsmodels.api as sm
from sklearn.linear_model import Lasso
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
import shap

import datatable as dt
from pandas.tseries.offsets import BDay
from calendar import monthrange
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BDay 
from pandas.tseries.offsets import MonthEnd, MonthBegin

import warnings
from pandas.core.common import SettingWithCopyWarning
warnings.filterwarnings(action='ignore')
warnings.filterwarnings("ignore", category=SettingWithCopyWarning)

import logging
logging.basicConfig(level='INFO')
logging.basicConfig(level=logging.ERROR)
logging.getLogger('fbprophet').setLevel(logging.ERROR) 
logging.getLogger('matplotlib').setLevel(logging.WARNING)

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh
import feature_selection_util as fs



'''
########################################################################################
아래 함수는 중요변수 선택로직 중 ac_preprocess_util, feature_selection_util를 둘다 사용함
########################################################################################
'''



def get_prophet_rank(seleted_col, target_name, selected_df, uni_pro_rslt, val_peri, train_peri, col_gubun):
    
    result_temp = pd.DataFrame()
    temp = selected_df.copy()
    temp_train_dates = train_peri
    temp_val_dates = val_peri

    ## Make temp df for linear model fit
    ## AND Make col's value to trend
    linear_temp = pd.merge(uni_pro_rslt, temp.reset_index(), how = 'left', on = 'DATE')
    linear_temp = linear_temp.set_index('DATE')
    linear_temp[col+'_TREND'] = prep.get_gam_trend(linear_temp,col, n_splines = 25).values
    
    linear_columns = [x for x in linear_temp.columns.tolist() if 'trend' in x.lower()] + [seleted_col]
    linear_temp = linear_temp[linear_columns]
    
    ## Scaler fit for cal diff
    scaler = RobustScaler()
    scaler.fit(linear_temp.loc[temp_train_dates])
    

    ## split Train/valid
    linear_Train = pd.DataFrame(scaler.transform(linear_temp.loc[temp_train_dates]), columns = linear_columns, index = temp_train_dates)
    linear_X_Train = linear_Train.drop([target_name+'_TREND', seleted_col], axis = 1)
    linear_Y_Train = linear_Train[[target_name+'_TREND']]

    linear_Val = pd.DataFrame(scaler.transform(linear_temp.loc[temp_val_dates]), columns = linear_columns, index = temp_val_dates)
    linear_X_Val = linear_Val.drop([target_name+'_TREND', seleted_col], axis = 1)
    linear_Y_Val = linear_Val[[target_name+'_TREND']]

    # Fit the model to the training data
    linear_model = sm.OLS(linear_Y_Train, linear_X_Train).fit()
    linear_predict = linear_model.predict(linear_X_Val)
    linear_Y_Val['PRED'] = linear_predict

    ## Get perform score
    corr = prep.corr_quick(linear_Y_Val).loc['PRED',target_name+'_TREND']    
    trend_value_diff = prep.mean_squared_error(linear_temp[col+'_TREND'], linear_temp[col]) ** 0.5
    rsd_diff = abs(abs((linear_temp.std() / linear_temp.mean())[col]) - abs((linear_temp.std() / linear_temp.mean())[col+'_TREND']))
    
    result_temp.loc[seleted_col, f'{col_gubun}_corr'] = corr.round(3)
    result_temp.loc[seleted_col, f'{col_gubun}_p_value'] = linear_model.pvalues[-1].round(3)
    result_temp.loc[seleted_col, f'{col_gubun}_llf'] = linear_model.llf.round(3)
    result_temp.loc[seleted_col, f'{col_gubun}_trend_value_diff'] = trend_value_diff.round(3)
    result_temp.loc[seleted_col, f'{col_gubun}_rsd_diff'] = rsd_diff.round(3)
    
    return result_temp



def get_xgb_rank(df, target_name, train_peri, val_peri, col_gubun, params, permutation_iter = 5):
    
    return_df = pd.DataFrame()
    ##################################################
    temp_input = df.copy()
    temp_train = train_peri
    temp_val = val_peri
    
    ##################################################
    temp_Y_Train = temp_input[[target_name]].loc[temp_train]
    temp_X_Train = temp_input.drop(target_name, axis = 1).loc[temp_train]
    
    temp_X_Val = temp_input.drop(target_name, axis = 1).loc[temp_val]
    temp_Y_Val = temp_input[[target_name]].loc[temp_val]
    
    ################################################## 
    xgb_reg = XGBRegressor(**params).fit(temp_X_Train,temp_Y_Train)
    feature_importances = xgb_reg.feature_importances_
    
    tree_explainer = shap.TreeExplainer(xgb_reg) ## TreeExplainer 객체 생성
    shap_values = tree_explainer.shap_values(temp_X_Val) ## SHAP Value
    feature_names = temp_X_Val.columns ## 변수명

    for i in range(len(feature_names)):
        feature_imp = np.mean(np.abs(shap_values[:, i]))
        return_df.loc[feature_names[i],f'{col_gubun}_xgb_sh_score'] = feature_imp
        return_df.loc[feature_names[i],f'{col_gubun}_xgb_importance'] = feature_importances[i]
        
    ## Cal feature importance using permutation
    impact_cols =  return_df[return_df[f'{col_gubun}_xgb_sh_score'] > 0].index.tolist()     
    xgb_premuted = XGBRegressor(**params).fit(temp_X_Train[impact_cols],temp_Y_Train)
    premuted_imp_lst  = fs.permutation_importance(xgb_premuted, temp_X_Val[impact_cols], temp_Y_Val, prep.mean_squared_error, n_iterations = permutation_iter)
    
    for i in range(len(impact_cols)):
        premuted_imp = premuted_imp_lst[i]
        return_df.loc[impact_cols[i],f'{col_gubun}_xgb_pm_score'] = premuted_imp           
        
    return_df = return_df.fillna(0)
    return return_df


def get_lasso_rank(df, target_name, train_peri, val_peri, col_gubun, alpha = 0.01, permutation_iter = 5):
    
    """
        input:  X_train : pd.DataFrame
                y_train : pd.DataFrame
                alpha : float (0.01)
        output:lasso_result : pd.DataFrame
        description: 
    """  
    
    return_df = pd.DataFrame()
    
    ##################################################
    temp_input = df.copy()
    temp_train = train_peri
    temp_val = val_peri
    input_alpha = alpha
    ##################################################
    
    ##################################################
    temp_Y_Train = temp_input[[target_name]].loc[temp_train]
    temp_X_Train = temp_input.drop(target_name, axis = 1).loc[temp_train]
    
    temp_X_Val = temp_input.drop(target_name, axis = 1).loc[temp_val]
    temp_Y_Val = temp_input[[target_name]].loc[temp_val]
    ##################################################

    lasso = Lasso(alpha=input_alpha)
    lasso.fit(temp_X_Train,temp_Y_Train)    
    linear_explainer = shap.explainers.Linear(lasso, temp_X_Train, main_effect = True) ## TreeExplainer 객체 생성
    shap_values = linear_explainer.shap_values(temp_X_Val) ## SHAP Value
    feature_names = temp_X_Val.columns ## 변수명
    lasso_coefficients = lasso.coef_
    
    for i in range(len(feature_names)):
        feature_imp = np.mean(np.abs(shap_values[:, i]))
        return_df.loc[feature_names[i],f'{col_gubun}_lasso_sh_score'] = feature_imp
        return_df.loc[feature_names[i],f'{col_gubun}_lasso_coef'] = lasso_coefficients[i]
        
    ## Cal feature importance using permutation
    impact_cols =  return_df[return_df[f'{col_gubun}_lasso_sh_score'] > 0].index.tolist()     
    lasso_premuted = Lasso(alpha=input_alpha)
    lasso_premuted.fit(temp_X_Train[impact_cols],temp_Y_Train)
    premuted_imp_lst  = fs.permutation_importance(lasso_premuted, temp_X_Val[impact_cols], temp_Y_Val, prep.mean_squared_error, n_iterations = permutation_iter)
    
    for i in range(len(impact_cols)):
        premuted_imp = premuted_imp_lst[i]
        return_df.loc[impact_cols[i],f'{col_gubun}_lasso_pm_score'] = premuted_imp   
    return_df = return_df.fillna(0)
    return return_df


def get_bootstrap_interval(selected_df, sigma_coef, do_log = True):
    temp = selected_df.copy()
    if do_log:
        bt_mean,_,bt_interval = prep.Bayesian_bootstrap(np.log(temp + 1e-5))
        log_sigma = np.log(temp + 1e-5).std()
        upper = max(bt_interval) + sigma_coef*log_sigma
        lower = min(bt_interval) - sigma_coef*log_sigma
    else:
        bt_mean,_,bt_interval = prep.Bayesian_bootstrap(temp)
        sigma = temp.std()
        upper = max(bt_interval) + sigma_coef*sigma
        lower = min(bt_interval) - sigma_coef*sigma
        
    return upper, lower

def get_col_summary(df, var_meta, remove_bokm = True):
    
    temp_df = df.copy()
    ## 원천별 Var 정리
    input_col_lst = list(temp_df.columns)

    rslt_df = pd.DataFrame(index = input_col_lst)
    rslt_df.reset_index(inplace = True)
    rslt_df.columns = ['VAR_NAME']

    rslt_df['ORG_VAR_NAME'] = [prep.get_org_var_name(x) for x in rslt_df['VAR_NAME']] 

    var_meta_selected = var_meta[var_meta['VAR_NAME'].isin(rslt_df['ORG_VAR_NAME'])][['VAR_NAME','SRC1', 'FREQ', 'ESSENTIAL']]

    rslt_df = pd.merge(rslt_df, var_meta_selected.rename(columns = {'VAR_NAME' : 'ORG_VAR_NAME'}) , how = 'left', on = 'ORG_VAR_NAME')
    rslt_df['KEY'] = rslt_df['SRC1'] + rslt_df['FREQ'] + rslt_df['ESSENTIAL'].astype(str)
    
    if remove_bokm:
        rslt_df = rslt_df[~rslt_df['KEY'].isin([x for x in rslt_df['KEY'] if 'BOKM' in x])].reset_index(drop = True)

    ## ESSENTIAL 로 묶기
    rslt_df['KEY'] = np.where(rslt_df['KEY'].isin([x for x in rslt_df['KEY'] if '1' in x]), 'ESSENTIAL',rslt_df['KEY'])
    
    return rslt_df



#############################################################################################
## Setting path
## RAW는 개발/운영 상관없이 하나만 사용
path_RAW = dlp.dataset_paths['RAW'] +'/data/'
path_RAW_COMMON = path_RAW+'COMMON/'
path_RAW_AC = path_RAW+'KOREX/'

## time check
start = time.time()

## Setting run date
today_real = datetime.today().strftime("%Y-%m-%d") ## 전처리도 Real기준
#today = (datetime.today() + BDay(0)).strftime("%Y-%m-%d")
today = sys.argv[1] # 모델 실행일자
select_date = today


## import from
# target_db = 1
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)
load_db = 1 # VARMETA와 TARGET은 운영 DB에서만 가져옴

if target_db==1:
    path_AMD = dlp.dataset_paths['AML'] +'/data/'
    path_PREP = dlp.dataset_paths['PREP'] +'/data/'
    path_LOG_rtrn = dlp.dataset_paths['LOG'] +'/rtrn/'
else:
    path_AMD = dlp.dataset_paths['AML_D'] +'/data/'
    path_PREP = dlp.dataset_paths['PREP_D'] +'/data/'
    path_LOG_rtrn = dlp.dataset_paths['LOG_D'] +'/rtrn/'
    
## today Log Path
path_LOG_today = path_LOG_rtrn + today_real+'/'    

## fs path
path_PREP_prep = path_PREP+'prep/'
path_PREP_fs = path_PREP+'fs/'
path_fs = path_PREP_fs+'FS'+select_date+'/'


# 일별 전처리 완료 개별 파일 저장 경로
path_PREP_prep = path_PREP+'prep/'
path_done = path_PREP_prep+'DONE'+today+'/'


### make path
for indiv_path in [path_LOG_rtrn, path_PREP_prep, path_PREP_fs, path_fs, path_LOG_today, path_done]:
    os.makedirs(indiv_path, exist_ok = True)

## make log df
df_log = pd.DataFrame([0],columns = ['status'])
df_log['TODAY'] = today

## import var_meta
var_meta = dbh.select_data('VAR_META', load_db)

## Target_name
target_name = 'USDKRW'

## About date
## hardcoded
end_date = (pd.to_datetime(today) - relativedelta(months=int(3))).strftime('%Y-%m')
end_date = end_date+ '-' + str(monthrange(year=int(end_date.split('-')[0]), month=int(end_date.split('-')[1]))[1])

train_end_date = (pd.to_datetime(end_date) - relativedelta(months=int(3))).strftime('%Y-%m')
train_end_date = train_end_date+ '-' + str(monthrange(year=int(train_end_date.split('-')[0]), month=int(train_end_date.split('-')[1]))[1])

## Bulk 데이터 read and merge
bulk_lst = sorted(glob.glob(path_done+'BULK*.csv'))
df_prep_whole = pd.DataFrame(index = pd.date_range(start = '2015-01-01', end = today, freq = 'b').strftime('%Y-%m-%d'))

var_meta_slice = var_meta[var_meta.FILTERED == 0]
ac_features = var_meta_slice.VAR_NAME.tolist()

for bulk_path in bulk_lst:
    df_bulk = pd.read_csv(bulk_path, index_col = 0)
    features_filt = [c for c in df_bulk.columns if prep.get_org_var_name(c) in ac_features]
    df_bulk = df_bulk.loc[:,features_filt]
    if 'INV_' in bulk_path:
        df_bulk = prep.remove_ohl(df_bulk)
    elif 'INFO_' in bulk_path:
        continue
    else:
        pass
    df_prep_whole = pd.merge(df_prep_whole, df_bulk, left_index = True, right_index = True, how = 'outer')
    
########################
# 수집완료된 데이터 (한판) 저장
# --> 파생변수 적용 X, Robust Scalining 적용  X

## 변동계수 기준 변수 삭제
## 1) 최근 1년과 그전의 변동계수가 크게 변하는경우
## 2) 개별 변수의 변동계수가 상/하위 2.5%인경우
## ※ 환율의 변동계수는 0.035967
df_prep_whole1, cv_drop_lst = prep.coef_variation_drop(df_prep_whole, today)

# hardcoded
## 2024.3.4 추가
## 결측값 기준 변수 삭제
log_lvi_path = dlp.dataset_paths['LOG'] + f'/opr/{select_date}/{select_date}/df_crawling_monitoring.csv'  ## 이부분은 2024.06.14 추가함
df_log_lvi = pd.read_csv(log_lvi_path, encoding='cp949')                                                  ## 이부분은 2024.06.14 추가함

daily_drop_list = sorted(df_log_lvi[(df_log_lvi['FREQ'].isin(['W','D'])) & (df_log_lvi['LAST_UPDATE'] < end_date)]['FEATURE_NAME'].unique()) ## D,W -- 3개월 
nondaily_drop_list = sorted(df_log_lvi[(~df_log_lvi['FREQ'].isin(['W','D'])) & (df_log_lvi['LAST_UPDATE'] < train_end_date)]) ## M, Q -- 6개월
prep_drop_list = daily_drop_list + nondaily_drop_list

df_prep_whole1 = df_prep_whole1.loc[:, ~df_prep_whole1.columns.isin(prep_drop_list)]




print(f'BEFORE CV drop : {df_prep_whole.shape}')
print(f'AFTER CV drop : {df_prep_whole1.shape}')

df_prep_whole = df_prep_whole1.copy()
del df_prep_whole1

df_prep_whole.to_csv(path_fs+'df_main_var_with_BOKM'+today+'.csv')
## 
total_drop_list = cv_drop_lst+prep_drop_list
with open(f"{path_fs}total_droplst_{today}.pkl", 'wb') as f:
    pickle.dump(total_drop_list, f)


'''
####################################################################################
## 1차 변수선택 - Automl
## 원천별로 , 예측 길이별로 적합
####################################################################################
'''
print('AUTOML START')
dlp.logger.info('AUTOML START')

## BOK Monthly remove
## 과거 히스토리로, 현업과 논의후 BOK Monthly를 제거하기로함
## 사견으로는 Daily 변수만 사용하는게 좋을듯

df_col_summary = get_col_summary(df_prep_whole, var_meta) ## BOK monthly가 제거되어 나옴
df_prep_wo_BOKM = df_prep_whole[df_col_summary['VAR_NAME'].tolist()]
df_prep_wo_BOKM.to_csv(path_fs+'df_main_var_'+today+'.csv')

print(f'BEFORE BOK monthly drop : {df_prep_whole.shape}')
print(f'AFTER BOK monthly drop  : {df_prep_wo_BOKM.shape}')

df_prep_whole_renew = df_prep_wo_BOKM.copy()
""
# hardcoded param for automl
metric = 'MAPE'

shift_len = [20, 80]
df_rs_dict = {}
for shift in shift_len:
    target_model = 'M+1' if shift == 20 else 'M+4'
    print(f"{target_model} Start")        

    # shift로 인해 학습에 사용 가능한(타겟값이 존재하는) 날짜까지만 사용 
    trainable_date = prep.get_biz_past_date(today, shift)
    target = dbh.select_data('TARGET', load_db)
    target.set_index('DATE', inplace = True)
    target = pd.DataFrame(target.loc[:today,target_name])

    df_main_var_w_target = pd.merge(df_prep_whole_renew, target, left_index = True, right_index = True, how = 'outer')
    df_main_var_w_target[target_name] = df_main_var_w_target[target_name].shift(-shift)
    df_main_var_w_target = df_main_var_w_target.dropna()

    ## Make time vars --> 이거 때문에 Shift별로 따로 적합 하였음
    time_var_lst, time_df_scaled = prep.get_time_vars(df_main_var_w_target[target_name], shift)
    df_main_var_w_target = pd.merge(df_main_var_w_target, time_df_scaled, how = 'left', left_index = True, right_index = True)    

    ## train_rate : 최근 1년을 Test 기간으로 설정
    before_1year = (pd.to_datetime(trainable_date) - relativedelta(years = 1) + BDay(0)).strftime('%Y-%m-%d')
    train_rate = 1- df_main_var_w_target.loc[before_1year:].shape[0] / df_main_var_w_target.shape[0]

    ## ranksum_df
    df_fi_ranksum = pd.DataFrame((df_col_summary['VAR_NAME'].tolist() + time_var_lst), columns = ['VAR_NAME'])

    ## Automl by scr
    model_name_lst = ['lasso', 'et', 'lightgbm']
    for model_name in model_name_lst:
        rank_df = pd.DataFrame()
        for key in df_col_summary['KEY'].unique():
            backup_path = path_fs + f'/result_backup/{key}/'
            os.makedirs(backup_path, exist_ok = True)            

            print(f'Start {key} run with {model_name}')
            seleted_col = df_col_summary[df_col_summary['KEY'] == key]['VAR_NAME'].tolist()
            seleted_col = seleted_col + time_var_lst
            df_temp = df_main_var_w_target[seleted_col + [target_name]].copy()

            ## Cal feature importance
            try:
                df_fi_rank = fs.calc_feature_importance(df_temp, model_name, target_name, shift, today, backup_path, train_rate)
            except Exception as err:
                print(err)
                df_fi_rank = pd.DataFrame(columns =['VAR_NAME'])
                continue
            rank_df = rank_df.append(df_fi_rank)
            print(f'DONE {key} run with {model_name}')

        ## Rank 전처리
        group_by_var = [x for x in rank_df.columns if ('Coef' in x ) | ('Importance' in x)][0]
        rank_df_sum = rank_df.groupby('VAR_NAME')[group_by_var].mean().reset_index().copy()
        rank_df_sum[model_name+'_RANK'] = rank_df_sum[group_by_var].rank(ascending = False, method = 'max')

        ## Fnl save
        df_fi_ranksum = pd.merge(df_fi_ranksum, rank_df_sum, on = 'VAR_NAME', how = 'outer')

    df_fi_ranksum = df_fi_ranksum[~df_fi_ranksum['VAR_NAME'].isin(time_var_lst)]
    df_rs = df_fi_ranksum.copy().fillna(0)
    df_rs.to_csv(path_fs+'automl_fs_'+str(shift)+'_'+today+'.csv')
    df_rs_dict[target_model] = df_rs



###############################################################################
# # 임시 적용 code
# df_rs_dict = {}
# df_rs_dict['M+1'] = pd.read_csv(path_fs+'automl_fs_20_'+today+'.csv', index_col = 0)
# df_rs_dict['M+4'] = pd.read_csv(path_fs+'automl_fs_80_'+today+'.csv', index_col = 0)



################################################################################
# 파생변수 생성 및 전처리 시작
# ###############################################################################
print('Making Derived Variable and Preprocessing for Multicollinearity')
dlp.logger.info('Making Derived Variable and Preprocessing for Multicollinearity')

shift_len = [20, 80]
for shift in shift_len:
    target_model = 'M+1' if shift == 20 else 'M+4'
    ## M+1보다 M+4의 파생변수가 더 많이 생성되는 경향이 있어, 차이를 둠
    ## 70 : 30 = 0.3 : x --> x = 0.128, 약 0.13
    automl_select_rate = 0.3 if shift == 20 else 0.13
    
    print(f"{target_model} Start")        
    
    ########################################################################################################
    ############### 상위 30% 변수 선택
    ########################################################################################################
    df_rs = df_rs_dict[target_model].copy()
    df_main = pd.read_csv(path_fs+'df_main_var_'+today+'.csv',index_col = 0)
    automl_ranksum, df_zero = fs.get_automl_ranksum(df_rs)
    

    print('@ ZERO_RATE_PRINT')
    print(f"{target_model} : \n{tabulate(df_zero, headers='keys', tablefmt='psql')}")
    automl_result_vars = automl_ranksum.copy()
    automl_selected_size = int(automl_result_vars.shape[0]*automl_select_rate) 
    automl_selected_lst = automl_result_vars.sort_values('WT_RANKSUM', ascending = False).head(automl_selected_size)['VAR_NAME'].tolist()
    
    print(f"@ Drop zero var result :")
    print(f"{target_model} Automl select size {automl_selected_size}")
    print(f"{target_model} Model AS-IS {len(automl_result_vars)} / TO-BE : {len(automl_selected_lst)}")
    print('\n')    
    
    ############### Save Drop Var
    if shift == 20 :
        drop_var_lst_20 = sorted(x for x in automl_result_vars if x not in automl_selected_lst)
    else:
        drop_var_lst_80 = sorted(x for x in automl_result_vars if x not in automl_selected_lst)
        drop_var_df = pd.DataFrame([drop_var_lst_20, drop_var_lst_80], index = ['M+1', 'M+4']).T
        drop_var_df.to_csv(path_fs + f'drop_var_df_{select_date}.csv')    

    ########################################################################################################
    ############### 파생변수 생성
    ########################################################################################################
    
    ############### Automl로 선택된 변수만 남기기
    df_imp = df_main.loc[:,automl_selected_lst]
                    
    ############### Make scr info tavle
    col_info_df = pd.DataFrame(df_imp.columns, columns = ['VAR_NAME'])
    col_info_df['ORG_VAR_NAME'] = [prep.get_org_var_name(x) for x in col_info_df['VAR_NAME']]
    col_info_df = pd.merge(col_info_df, var_meta[['VAR_NAME', 'SRC1', 'SRC2','FREQ']].rename(columns = {'VAR_NAME' : 'ORG_VAR_NAME'}), how = 'left', on = 'ORG_VAR_NAME')
    col_info_df['SRC'] = col_info_df.apply(lambda x : '_' +x['SRC1'] + '_' + x['SRC2'], axis = 1)

    ############### 파생변수 생성
    data_ti, df_add7, ti_only = prep.generate_derived_var_new(df_imp, df_imp, col_info_df[['VAR_NAME','SRC']])

    print(data_ti.shape, df_add7.shape, ti_only.shape)
    print('df_merge shape : ',df_imp.shape)
    ############### 파생변수 checkpoint 경로로 변경
    ti_only.to_csv(path_fs+f'{shift}_ti_only_v'+today+'.csv')

    select_feat_gdelt = prep.create_select_feat_gdelt(path_done)
    gkg_ti, df_gkg = prep.generate_gdelt_var(df_imp, select_feat_gdelt)

    ############### 파생변수 checkpoint 경로로 변경
    df_gkg.to_csv(path_fs+f'{shift}_gdelt_ti_only_v'+today+'.csv')

    df_whole = pd.merge(df_imp, ti_only, left_index = True, right_index = True, how = 'outer')
    df_whole_gdelt = pd.merge(df_whole, df_gkg, left_index = True, right_index = True, how = 'outer')

    ############### 파생변수 checkpoint 경로로 변경
    df_whole_gdelt.to_csv(path_fs+f'{shift}_df_imp_ti_v'+today+'.csv')

    df_whole_gdelt.index  = pd.to_datetime(df_whole_gdelt.index)
    df_whole_gdelt = prep.remove_missing_renew(df_whole_gdelt)

    ############### Drop nan
    print(f"Before Dropna : {df_whole_gdelt.shape}")
    df_whole_gdelt = df_whole_gdelt.dropna(axis = 1)
    print(f"After Dropna : {df_whole_gdelt.shape}")

    ############### log 함수 내에 EDA함수 실행을 위한 dummy param
    params = {
        'freq' : 'D',
        'obs_start_date' : '2015-01-01',
        'obs_end_date' : today,
        'obs_min_date_miss' : '2015-01-01' ,
        'obs_max_date_miss' : '2015-01-31',
        'obs_min_date' : '2016-02-01',
        'obs_max_date' : '2016-03-01',
    }

    ############### path_log에 저장
    df_log, skew_tot, eda = prep.log_action(df_whole_gdelt, params)
    df_log.to_csv(path_fs+f'{shift}_df_log_v'+today+'.csv')
    
    ############### 스케일링 및 저장(M+1/M+4 나눠서 저장)
    df_scaled = prep.scale(df_log, 'robust') 
    df_scaled.to_csv(path_fs+f"{shift}_df_scaled_before_cleaned_v{today}.csv")
    
    ############### Anomy replace
    df_scaled_cleaned = df_scaled.copy()
    for col in df_scaled.columns:
        df_scaled_cleaned[col] = prep.gaussian_replace(df_scaled, col, mean_period = -shift, replace_na = True, apply_diff = True)
        df_scaled_cleaned[col] = prep.gaussian_replace(df_scaled, col, mean_period = -shift, replace_na = True, apply_diff = False)
    df_scaled_cleaned.to_csv(path_fs+f'{shift}_df_scaled_v'+today+'.csv')    
    df_scaled = df_scaled_cleaned.copy()
    
    del df_scaled_cleaned
    


"""
###########################################################
## 다중 공선성 제거
###########################################################
"""
shift_len = [20, 80]
df_scaled_dict = {}
for shift in shift_len:
    model_type = ('M+1' if shift == 20 else 'M+4')
    dlp.logger.info(f"{model_type} Remove Multicollinearity start")
    df_scaled_path = sorted(glob.glob(path_fs+f"{shift}_df_scaled_v{today}.csv"))[0]
    df_scaled = dt.fread(df_scaled_path).to_pandas()
    df_scaled = df_scaled.rename(columns = {'Date' : 'DATE'}).set_index('DATE')
    df_scaled.index = df_scaled.index.strftime('%Y-%m-%d')
    
    fs_today = today
    
    ############### import 'TARGET'
    target = dbh.select_data('TARGET', load_db).set_index('DATE')[['USDKRW']]

    ############### merge target, scaled
    df_scaled_wtarget = pd.merge(df_scaled, target, how = 'left', left_index = True, right_index = True)
    print(f"origin_col's len : {df_scaled_wtarget.shape[1]-1}")

    """
    ###########################################################
    ## Target과 상관계수가 0.95 미만
    ###########################################################
    """

    corr_matrix = prep.corr_quick(df_scaled_wtarget)
    corr_matrix['USDKRW_ABS'] = abs(corr_matrix['USDKRW'])
    corr_matrix = corr_matrix.sort_values('USDKRW_ABS', ascending = False)

    corr_filter = corr_matrix[corr_matrix['USDKRW_ABS'] < 0.95].index
    corr_matrix = corr_matrix.loc[corr_filter, corr_filter]

    print(f"corr_filter's len : {len(corr_filter)-2}")

    """
    ###########################################################
    ## Volume 변수 포함 시, shift 종류 일원화 (M+1)
    ###########################################################
    """

    col_lst = list(corr_matrix.columns)
    print(f"col_lst's len : {len(col_lst) -2 }")

    all_vol = sorted([e for e in sorted(col_lst) if 'VOLUME' in e])
    not_vol = sorted([e for e in sorted(col_lst) if 'VOLUME' not in e])
    print(f"all_vol's len : {len(all_vol)}")
    print(f"not_vol's len : {len(not_vol) -2 }")

    unique_vol = sorted(set(list(map(lambda x: x.split('^')[0], all_vol))))

    vol_dict = dict()

    for vol in unique_vol:
        vol_dict[vol] = []

    for vol in all_vol:
        vol_dict[vol.split('^')[0]].append(vol)

    vol_lst = []

    for e in vol_dict.keys():
        cnt = 0
        for ti in sorted(vol_dict[e]):
            if (cnt == 1) and 'shift' in ti: continue;
            vol_lst.append(ti)
            if 'shift' in ti: cnt+=1

    join_vol = all_vol + not_vol
    print(f"join_vol's len : {len(join_vol)}")

    """
    ####################################################################
    ## X 간 상관계수 0.95 이하로 변수 선택 (다중공선성 제거, M+1)
    ####################################################################
    """

    corr_matrix = corr_matrix.loc[join_vol,join_vol]

    upper =  corr_matrix.where(np.triu(np.ones(corr_matrix.shape),k=1).astype(np.bool))
    drop_var_list = [x for x in upper.columns if any(abs(upper[x]) > 0.95)]

    fnl_col_lst = [x for x in join_vol if x not in drop_var_list]
    print(f"fnl_col_lst's len : {len(fnl_col_lst)}")
    print(f"drop vars len : {len(drop_var_list)}")
    df_scaled_tune = df_scaled_wtarget[fnl_col_lst]
    df_scaled_dict[model_type] = df_scaled_tune.copy() 
    dlp.logger.info(f"{model_type} Remove Multicollinearity done")

    

"""
####################################################################
## Ranksum 계산
####################################################################
"""


print('Calculating Ranksum')
dlp.logger.info('Calculating Ranksum')

## Ranksum rslt detail save path
ranksum_save_path = path_fs + 'ranksum_rslt_detail/'
os.makedirs(ranksum_save_path, exist_ok = True)

scores_filtered_dict = {}
shift_len = [20, 80]

for shift in shift_len:
    model_type = ('M+1' if shift == 20 else 'M+4')
    shift_coef = (4 if shift == 20 else 2)
    dlp.logger.info(f"{model_type} ranksum cal start")
    
    df_scaled_tune = df_scaled_dict[model_type].copy()
    independent_vars = df_scaled_tune.columns.tolist()

    target = dbh.select_data('TARGET', load_db)
    target.set_index('DATE', inplace = True)
    target = pd.DataFrame(target.loc[:fs_today, target_name]) # fs_today 까지

    # Get time vars
    time_var_lst, time_df_scaled = prep.get_time_vars(target, shift)

    # Join df_sacled and time_vars
    time_df_scaled = time_df_scaled[time_var_lst]
    joined_target = pd.merge(target, time_df_scaled, how = 'inner',left_index = True, right_index = True)
    df_scaled_target = pd.merge(df_scaled_tune, joined_target, left_index = True, right_index = True, how = 'outer') 

    ## Set Validation len
    ## Validation 구간 비중(누적) : 30 / 60 / 90 / 100
    ## --> 구간설정에 큰 의미를 두고 나누지않음
    validation_len = int((df_scaled_target.shape[0] - shift*shift_coef) * 0.3) 
    validation_idx = list(range(0,df_scaled_target.shape[0], validation_len))
    validation_idx = validation_idx + [(df_scaled_target.shape[0] - shift*shift_coef)]
    validation_dates = [df_scaled_target.index[x] for x in validation_idx if x > 0]   

    ##### apply Cross Validation
    print('START Cal Validation Perform')
    dlp.logger.info("ranksum - Cal Validation Perform start")
    scores_total_dict = {}
    for rslt_idx, val_date in enumerate(validation_dates):
        ################################################
        ## Make train/test set for ranksum cal
        ################################################
        whole = df_scaled_target.copy()
        whole[target_name] = whole[target_name].shift(-shift)
        whole = whole.dropna()
        whole_target = whole[[target_name]]

        ################################################
        ## split Train/ Test
        whole_dates = sorted(whole.index.tolist())
        test_dates = sorted([x for x in whole_dates if x > val_date])[:shift*shift_coef]
        train_dates = sorted([x for x in whole_dates if x < test_dates[0]])
        print(f'Check Train / Test Date\nTrain End date : {val_date}\nTest Start date : {test_dates[0]}')
        ################################################

        #################################################
        # Test 일자 기준 std가 상위 1% / 하위 1%를 제거함
        #################################################
        whole_std = pd.DataFrame(abs(whole.loc[test_dates].std() / (whole.loc[test_dates].mean() + 1e-3)), columns = ['test_std'])
        whole_std = whole_std.loc[independent_vars]
        std_filter = whole_std['test_std'].quantile([0.01, 0.99]).tolist()
        std_drop_vars = whole_std[~whole_std['test_std'].between(std_filter[0], std_filter[1])].index.tolist()

        whole = whole.drop(std_drop_vars, axis = 1)
        valid_independent_vars = [x for x in independent_vars if x not in std_drop_vars]
        print(f'std_drop_vars : {len(std_drop_vars)}')
        print(f'After std_drop : {whole.shape}')        

        ## Make prophet df
        prophet_df = whole_target.loc[train_dates].copy()
        prophet_df = prophet_df.reset_index().rename(columns = {'DATE' :'ds','USDKRW' :'y'})

        # Cal Prophet rank
        m = Prophet(yearly_seasonality = True,
                    weekly_seasonality = False,
                    daily_seasonality = False,
                    interval_width=0.95) #신뢰구간 0.95로 변경(default: 0.8)
        m.add_seasonality(name='monthly', period = 20, fourier_order=10)
        m.fit(prophet_df)

        # Access fitted trend and seasonality components
        fitted_components = m.predict(pd.DataFrame(train_dates+test_dates, columns = ['ds']))
        fitted_components = fitted_components[['ds','trend']]
        fitted_components['DATE'] = fitted_components['ds'].apply(lambda x:x.strftime('%Y-%m-%d'))
        fitted_components['USDKRW_TREND'] = prep.get_gam_trend(whole_target,'USDKRW', n_splines = 100).loc[fitted_components['DATE'].values].values
        fitted_components = fitted_components.drop(['ds'], axis = 1)

        xgb_params = {'max_depth' : 20,
                      'learning_rate' : 0.2,
                      'reg_lambda' : 2.0,
                      'reg_alpha' : 1.0,                            
                      'eval_metric' : 'rmse',
                      'n_estimators':100}

        lasso_alpha = 0.01
        permutation_iter = 30 # 통계적 유의성 확보를 위한 최소단위

        print('START Prophet RANK cal')
        dlp.logger.info("ranksum - Prophet rank cal start")
        prophet_score_df = pd.DataFrame(index = valid_independent_vars)
        val_name = f'{rslt_idx+1}th_try'
        ranksum_collect = pd.DataFrame()
        for col in tqdm(valid_independent_vars):
            run_vars = time_var_lst+[target_name, col]
            seleted_whole = whole[run_vars].copy()
            ranksum_rslt = get_prophet_rank(col, target_name, seleted_whole, fitted_components, test_dates, train_dates,val_name)
            ranksum_collect = ranksum_collect.append(ranksum_rslt)
            
        for col in tqdm(ranksum_collect.columns):
            if '_diff' in col:
                bt_upper, bt_lower = get_bootstrap_interval(ranksum_collect[col], sigma_coef = 2)
                ranksum_collect[col.replace('_diff','_cut')] = [0 if ((x > bt_upper) | (x < bt_lower)) else 1 for x in np.log(ranksum_collect[col] + 1e-5)]
        ranksum_collect[f"{val_name}_bt_cut"] = ranksum_collect[[x for x in ranksum_collect.columns if '_cut' in x]].sum(axis =1).values            

        prophet_score_df = pd.concat([prophet_score_df, ranksum_collect], axis = 1)
        prophet_score_df = prophet_score_df.sort_values([f'{val_name}_p_value',f'{val_name}_bt_cut',f'{val_name}_llf',f'{val_name}_corr' ], ascending = [True, False, False,False])
        prophet_score_df[f'{val_name}_prophet_rank'] = sorted(range(1,prophet_score_df.shape[0]+1), reverse = True)

        print('START XGB RANK')
        dlp.logger.info("ranksum - XGB rank start")
        xgb_result = get_xgb_rank(whole, target_name,train_dates,test_dates, val_name, xgb_params, permutation_iter = permutation_iter)
        xgb_result = xgb_result.loc[valid_independent_vars]
        xgb_result[f'{val_name}_xgb_fnl_score'] = xgb_result[f'{val_name}_xgb_sh_score']  * xgb_result[f'{val_name}_xgb_pm_score']

        print('START Lasso RANK')
        dlp.logger.info("ranksum - Lasso rank start")
        lasso_result = get_lasso_rank(whole, target_name,train_dates,test_dates, val_name, alpha = 0.01, permutation_iter = permutation_iter)
        lasso_result = lasso_result.loc[valid_independent_vars]
        lasso_result[f'{val_name}_lasso_fnl_score'] = lasso_result[f'{val_name}_lasso_sh_score']  * lasso_result[f'{val_name}_lasso_pm_score']

        print('START Corr RANK')
        dlp.logger.info("ranksum - Corr rank start")
        # Cal corr rank
        corr_result = fs.corr(whole.drop(time_var_lst, axis = 1), target_name)

        # Ranksum
        corr_result.reset_index(inplace = True)
        corr_result.columns = ['index', f'{val_name}_Corr']    

        corr_result = corr_result[corr_result['index'].isin(valid_independent_vars)]
        corr_result[f'{val_name}_Corr_abs'] = np.abs(corr_result[f'{val_name}_Corr'])
        corr_result = corr_result.set_index('index')

        score_collected_df = pd.merge(lasso_result.reset_index(), xgb_result.reset_index(), on = 'index', how = 'inner' )
        score_collected_df = pd.merge(score_collected_df, corr_result.reset_index(), on = 'index', how = 'inner' )
        score_collected_df = pd.merge(score_collected_df, prophet_score_df.reset_index(), on = 'index', how = 'inner' )
        scores_total_dict[rslt_idx] = score_collected_df

    scores_collected = pd.DataFrame(index = independent_vars)
    
    ## save to ranksum_save_path
    for rslt_idx in scores_total_dict:
        scores_total_dict[rslt_idx].to_csv(ranksum_save_path + f"fs_{shift}_{rslt_idx+1}th_score_cal_rslt.csv")
        scores_collected = pd.merge(scores_collected, scores_total_dict[rslt_idx].set_index('index'), left_index = True, right_index = True, how = 'left')
    scores_collected = scores_collected.fillna(0)

    ## Check len
    if (len(independent_vars) != scores_collected.shape[0]):
        print('Model rank is wrong')
        dlp.logger.info('Model rank is wrong')

    ## make_fnl_score
    scores_collected['lasso_filter'] = np.where(np.all(scores_collected[[x for x in scores_collected.columns if 'lasso_fnl_score' in x]] == 0,axis =1), 1 ,0)
    scores_collected['xgb_filter'] = np.where(np.all(scores_collected[[x for x in scores_collected.columns if 'xgb_fnl_score' in x]] == 0,axis =1), 1 ,0)
    scores_collected['prophet_filter'] = np.where(np.all(scores_collected[[x for x in scores_collected.columns if '_pvalue' in x]] > 0,axis =1), 1 ,0)
    scores_filtered = scores_collected[(scores_collected[['lasso_filter', 'xgb_filter', 'prophet_filter']].sum(axis = 1) < 3)].copy()
    print(f"FNL Col size\n - Before filterd : {scores_collected.shape[0]} \n - After filtered : {scores_filtered.shape[0]}")

    for rank_method in ['lasso','xgb','prophet','Corr']:
        scores_filtered[f'{rank_method}_fnl_summary'] = scores_filtered[[x for x in scores_filtered.columns if f'{rank_method}' in x and '_fnl_score' in x]].mean(axis = 1)
        if rank_method in ['prophet','Corr']:
            scores_filtered[f'{rank_method}_fnl_summary'] = scores_filtered[[x for x in scores_filtered.columns if f'{rank_method}' in x and (('_rank' in x) | ('_abs' in x))]].mean(axis = 1)

    ranksum = scores_filtered[list(x for x in scores_filtered.columns if '_fnl_summary' in x )].copy()
    ranksum['lasso_fnl_summary'] = np.where(ranksum['lasso_fnl_summary'] == 0, ranksum['lasso_fnl_summary'].min()*1.5, ranksum['lasso_fnl_summary'])
    ranksum['xgb_fnl_summary'] = np.where(ranksum['xgb_fnl_summary'] == 0, ranksum['xgb_fnl_summary'].min()*1.5, ranksum['xgb_fnl_summary'])
    ranksum = ranksum.rank(method='max',ascending=False) # 동점일 경우 가장 낮게

    ranksum.columns = ['lasso_fnl_rank', 'xgb_fnl_rank', 'Prophet_fnl_rank', 'Corr_fnl_rank']

    # 여기서 한번 저장
    ranksum['ranksum'] = ranksum.sum(axis = 1)
    ranksum.sort_values(by='ranksum', ascending=True, inplace=True)
    ranksum = ranksum.reset_index().rename(columns = {'index' : 'Field'})
    ranksum.to_csv(path_fs+f"fs_{shift}_Ranksum_summary_df.csv")
    print(ranksum.shape)
    dlp.logger.info(f"{model_type}'s ranksum done with {ranksum.shape} shape")
    scores_filtered_dict[model_type] = ranksum

# scores_filtered_dict = {}
# scores_filtered_dict['M+1'] = pd.read_csv(path_fs+f"fs_20_Ranksum_summary_df.csv", index_col = 0).copy()
# scores_filtered_dict['M+4'] = pd.read_csv(path_fs+f"fs_80_Ranksum_summary_df.csv", index_col = 0).copy()


"""
####################################################################
## 선·후행 분석
####################################################################
"""

print('Correlation analysis')
dlp.logger.info('Correlation analysis')

target = dbh.select_data('TARGET', load_db)
target.set_index('DATE', inplace = True)
target = pd.DataFrame(target.loc[:, target_name])

shift_len = [20, 80]

for shift in shift_len:
    model_type = ('M+1' if shift == 20 else 'M+4')
    f = shift
    
    m_rslt = scores_filtered_dict[model_type].copy()
    m_data = df_scaled_dict[model_type].copy()

    #m_rslt = pd.read_csv(path_fs+'fs_'+str(f)+'_'+today+'.csv')
    cols = m_rslt.Field.tolist()
    #m_data = pd.read_csv(path_fs+'df_scaled_v'+today+'.csv', index_col = 0)
    m_data = m_data.loc[:,cols]
    #m_data.index = pd.to_datetime(m_data.index)
    m_data = m_data['2015-01-01':today]

    bm_res_all_stack = pd.DataFrame()
    idx = 1 
    set_ = m_data.copy()
    target = target.loc[set_.index, :]
    data_with_target = pd.merge(m_data, target, left_index=True, right_index=True, how = 'left')
    set_=set_.reset_index(drop=True)

    col_list = set_.columns
    df_col = pd.DataFrame(data_with_target.columns.to_list(), columns = ['col'])

    #####################################################
    ## 03. 동행 기준 상관 계수 계산하기
    #####################################################
    corr_result = []
    for col in col_list:
        rho, p_val = stats.pearsonr(data_with_target[target_name], data_with_target[col])
        corr_result.append(pd.DataFrame({"col" : col, "Coef" : rho, "p_val" : p_val}, index=[0]))
    df_with_target_train_corr = pd.concat(corr_result, axis=0)
    df_with_target_train_corr.reset_index(inplace=True, drop=True)

    df_col = pd.merge(df_col, df_with_target_train_corr, on='col', how='left')
    df_col['p_val_0.05'] = df_col['p_val'].apply(lambda x: abs(x)<0.05)

    print("03. 상관 계수 계산 완료")
    print(datetime.now().strftime('%H:%M:%S'))

    #####################################################
    ## 05. Pearson 상관 계수 계산하기
    #####################################################
    ##### 필요 lag 값 생성
    fw_range = list(range(-100, 101, 1))

    fw_corr = []
    bw_corr = []

    j = 0
    for col in col_list:
        j = j+1
        ##### 컬럼에 대한 shift 값 생성
        data_fw = pd.concat(list(map(lambda x: pd.DataFrame({f'{col}_{str(x)}' : data_with_target[col].shift(x)}), fw_range)),axis=1)
        data_fw = pd.concat([data_with_target[target_name], data_fw], axis=1)

        # ## 기간 동일하게 맞추는 경우 아래 코드 주석 풀어서 사용
        # data_fw = data_fw[(data_fw.index >='2018-01-01') &  (data_fw.index <='2021-04-02')].copy()

        ##### 상관계수 생성
        rho = list(map(lambda x : data_fw[[target_name, x]].corr(method=lambda x, y: stats.pearsonr(x, y)[0])[target_name], data_fw.columns[1:].to_list()))
        rho = pd.DataFrame(pd.concat(rho))
        rho = rho[rho.index != target_name]
        rho.reset_index(inplace=True, drop=False)

        ##### p-value값 생성
        pval = list(map(lambda x : data_fw[[target_name, x]].corr(method=lambda x, y: stats.pearsonr(x, y)[1])[target_name], data_fw.columns[1:].to_list()))
        pval = pd.DataFrame(pd.concat(pval))
        pval = pval[pval.index != target_name]
        pval.reset_index(inplace=True, drop=False)

        rho_p_val = pd.merge(rho, pval, on ='index', how='outer')
        rho_p_val.columns = ['index','fw_corr', 'fw_p_val']

        # hardcoded param
        # 변수 선후행 분석 시 pearson r 검정 결과인 correlation과 p-value 중
        # p-value 기준으로 각 변수의 상관관계 유무를 확인 시 사용
        # p-value가 0.05이상인 경우 상관관계가 없음
        ##### p-value(0.05) 기준 유의미한 값 추출
        rho_p_val = rho_p_val[rho_p_val['fw_p_val'] < 0.05]
        rho_p_val.reset_index(inplace=True, drop=False)

        ##### lag의 양수, 음수에 따라 선행 후행 데이터셋 구분
        rho_p_val['lag'] = rho_p_val['index'].apply(lambda x : int(x.split('_')[-1]) if x.split('_')[-1] != col.split('_')[-1] else 0)

        rho_p_val_fw = rho_p_val[rho_p_val['lag'] >= 0]
        rho_p_val_bw = rho_p_val[rho_p_val['lag'] <= 0]

        ##### 상관계수값의 절대값 변경
        max_val_fw = rho_p_val_fw['fw_corr'].apply(lambda x: abs(x)).max()
        max_val_bw = rho_p_val_bw['fw_corr'].apply(lambda x: abs(x)).max()

        ##### 상관계수가 높아지는 lag 추출
        rho_p_val_fw_result = rho_p_val_fw[rho_p_val_fw['fw_corr'].apply(lambda x: abs(x))==max_val_fw]
        rho_p_val_bw_result = rho_p_val_bw[rho_p_val_bw['fw_corr'].apply(lambda x: abs(x))==max_val_bw]

        fw_corr.append(rho_p_val_fw_result)
        bw_corr.append(rho_p_val_bw_result)

        if j % 1000 == 0:
            print(f'>>>>>>> {str(j).zfill(5)}/{str(len(col_list[1:]))}')
            print('>>>>>>> '+datetime.now().strftime('%H:%M:%S'))

    # hardcoded param
    '''
    선후행 분석 시, 강/약선행과 동행을 구분하는 날짜 및 상관계수 기준은
    실험을 통해 정의한 수준이며 
    선후행 수준이 10일 이내인 경우 동행으로 정의
    상관계수 절댓값이 0.7 이상인 경우 강한 상관성을 갖는 것으로 정의함
    '''
    fw_corr_df = pd.concat(fw_corr, axis=0)
    fw_corr_df['index'] = fw_corr_df['index'].apply(lambda x: re.sub('_[-]{0,1}[0-9]{1,}$','',x).strip())
    fw_corr_df=fw_corr_df.drop('level_0', axis = 1, inplace =False) 
    fw_corr_df.columns = ['col', 'fw_corr','fw_p_val','fw_lag']
    bw_corr_df = pd.concat(bw_corr, axis=0)
    bw_corr_df['index'] = bw_corr_df['index'].apply(lambda x: re.sub('_[-]{0,1}[0-9]{1,}$','',x).strip()) 
    bw_corr_df=bw_corr_df.drop('level_0', axis = 1, inplace =False) 
    bw_corr_df.columns = ['col', 'bw_corr','bw_p_val','bw_lag']

    corr_df = pd.merge(fw_corr_df, bw_corr_df, on='col', how='outer')

    ##### 후행 lag 절대값 치환
    corr_df['bw_lag'] = corr_df['bw_lag'].apply(lambda x: abs(x))    

    ##### 기존 기준 Type 생성
    filters = [(corr_df.bw_lag > corr_df.fw_lag) & (corr_df.fw_lag == 0),   ### Type A : 후행인자, bw_lag > fw_lag & fw_lag == 0  
              (corr_df.fw_lag > corr_df.bw_lag) & (corr_df.bw_lag == 0),    ### Type B : 선행인자, fw_lag > bw_lag & bw_lag == 0  
              (corr_df.fw_lag == 0) & (corr_df.bw_lag == 0),                         ### Type C : 동행인자, fw_lag == bw_lag == 0
              (corr_df.fw_lag != 0) & (corr_df.bw_lag != 0) & (corr_df.fw_corr.apply(lambda x : abs(x)) >= corr_df.bw_corr.apply(lambda x : abs(x))), ### Type D : 선행우세, fw_coef >= bw_coef 
              (corr_df.fw_lag != 0) & (corr_df.bw_lag != 0) & (corr_df.bw_corr.apply(lambda x : abs(x)) >= corr_df.fw_corr.apply(lambda x : abs(x))) ### Type E : 후행우세, bw_coef >= fw_coef 
              ]

    types = ['후행', '선행', '동행', '선행우세', '후행우세']

    corr_df['TYPE'] = np.select(filters, types, default=np.nan)

    corr_df['TYPE'][(corr_df['bw_corr'].isna())] = '선행'
    corr_df['TYPE'][(corr_df['fw_corr'].isna())] = '후행'

    corr_df.columns = list(map(lambda x: (x+'_p').replace('col_p','col'), corr_df.columns.to_list()))
    corr_df = corr_df.drop_duplicates()

    ## 조정하기
    df_col = pd.merge(df_col, corr_df, on='col', how='left')
    df_col['TYPE_p'] = df_col['TYPE_p'].fillna('-')

    ## 10일 미만 동행으로 변경(lag & corr) : 동행 corr에 대해서 유의하지 않은 경우 NA
    df_col['fw_lag_p1'] = list(map(lambda x : 0 if x < 10 else x, df_col['fw_lag_p']))
    df_col['fw_corr_p1'] = df_col['fw_corr_p']
    df_col['bw_lag_p1'] = list(map(lambda x : 0 if x < 10 else x, df_col['bw_lag_p']))
    df_col['bw_corr_p1'] = df_col['bw_corr_p']

    df_col['fw_lag_p1'] = df_col['fw_lag_p1'].fillna(0)
    df_col['bw_lag_p1'] = df_col['bw_lag_p1'].fillna(0)    

    ##### 기간 동일하지 않을 시 --> fw_corr / bw_corr 을 동행 corr로 치환
    df_col['fw_corr_p1'][(df_col['fw_lag_p1']==0)&((df_col['fw_lag_p']<10)|(df_col['fw_lag_p'].isna()==True))] = df_col['Coef'][(df_col['fw_lag_p1']==0)&((df_col['fw_lag_p']<10)|(df_col['fw_lag_p'].isna()==True))]
    df_col['bw_corr_p1'][(df_col['bw_lag_p1']==0)&((df_col['bw_lag_p']<10)|(df_col['bw_lag_p'].isna()==True))] = df_col['Coef'][(df_col['bw_lag_p1']==0)&((df_col['bw_lag_p']<10)|(df_col['bw_lag_p'].isna()==True))]
    df_col['fw_corr_p1'][(df_col['fw_lag_p1']==0)&(df_col['p_val'].apply(lambda x: abs(x)>=0.5))] = np.nan
    df_col['bw_corr_p1'][(df_col['bw_lag_p1']==0)&(df_col['p_val'].apply(lambda x: abs(x)>=0.5))] = np.nan

    ##### 10일이하 동행으로 변경한 부분에 대해서 Type 생성
    filters = [(df_col.bw_lag_p1 > df_col.fw_lag_p1) & (df_col.fw_lag_p1 == 0),   ### Type A : 후행인자, bw_lag > fw_lag & fw_lag == 0  
               (df_col.fw_lag_p1 > df_col.bw_lag_p1) & (df_col.bw_lag_p1 == 0),    ### Type B : 선행인자, fw_lag > bw_lag & bw_lag == 0  
               (df_col.fw_lag_p1 == 0) & (df_col.bw_lag_p1 == 0),                         ### Type C : 동행인자, fw_lag == bw_lag == 0
               (df_col.fw_lag_p1 != 0) & (df_col.bw_lag_p1 != 0) & (df_col.fw_corr_p1.apply(lambda x : abs(x)) >= df_col.bw_corr_p1.apply(lambda x : abs(x))), ### Type D : 선행우세, fw_coef >= bw_coef 
               (df_col.fw_lag_p1 != 0) & (df_col.bw_lag_p1 != 0) & (df_col.bw_corr_p1.apply(lambda x : abs(x)) >= df_col.fw_corr_p1.apply(lambda x : abs(x))) ### Type E : 후행우세, bw_coef >= fw_coef 
              ]

    types = ['후행', '선행', '동행', '선행우세', '후행우세']

    df_col['TYPE_p1'] = np.select(filters, types, default=np.nan)
    df_col['TYPE_p1'] = df_col['TYPE_p1'].apply(lambda x: '-' if x=='nan' else x)    

    ##### 상관 계수 간의 차이 및 값을 고려하여 강/약을 고려한 Type 및 가중치 순위 생성
    df_col['corr_p_diff'] = (df_col['bw_corr_p1'].fillna(0) - df_col['fw_corr_p1'].fillna(0)).apply(lambda x : abs(x))

    filter_strong_weak = [(df_col['TYPE_p1']=='동행') & (df_col['fw_corr_p1'] >= 0.7),
                          (df_col['TYPE_p1']=='동행') & (df_col['fw_corr_p1'] < 0.4),
                          (df_col['TYPE_p1']=='동행') & (df_col['fw_corr_p1'] >= 0.4) & (df_col['fw_corr_p1'] < 0.7),
                          (df_col['TYPE_p1'].apply(lambda x : '선행' in x)) & (df_col['fw_corr_p1'] >= 0.7) & (df_col['corr_p_diff'] >= 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '후행' in x)) & (df_col['bw_corr_p1'] >= 0.7) & (df_col['corr_p_diff'] >= 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '선행' in x)) & (df_col['fw_corr_p1'] < 0.4) & (df_col['corr_p_diff'] >= 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '후행' in x)) & (df_col['bw_corr_p1'] < 0.4) & (df_col['corr_p_diff'] >= 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '선행' in x)) & (df_col['fw_corr_p1'] >= 0.7) & (df_col['corr_p_diff'] < 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '후행' in x)) & (df_col['bw_corr_p1'] >= 0.7) & (df_col['corr_p_diff'] < 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '선행' in x)) & (df_col['fw_corr_p1'] < 0.4) & (df_col['corr_p_diff'] < 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '후행' in x)) & (df_col['bw_corr_p1'] < 0.4) & (df_col['corr_p_diff'] < 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '선행' in x)) & (df_col['fw_corr_p1'] >= 0.4) & (df_col['fw_corr_p1'] < 0.7) & (df_col['corr_p_diff'] >= 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '후행' in x)) & (df_col['bw_corr_p1'] >= 0.4) & (df_col['bw_corr_p1'] < 0.7) & (df_col['corr_p_diff'] >= 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '선행' in x)) & (df_col['fw_corr_p1'] >= 0.4) & (df_col['fw_corr_p1'] < 0.7) & (df_col['corr_p_diff'] < 0.05),
                          (df_col['TYPE_p1'].apply(lambda x : '후행' in x)) & (df_col['bw_corr_p1'] >= 0.4) & (df_col['bw_corr_p1'] < 0.7) & (df_col['corr_p_diff'] < 0.05)]

    strong_weak_val =  ['강동행','약동행','동행','강선행','강후행','약선행','약후행','강선행우세','강후행우세','약선행우세','약후행우세','선행','후행','선행우세','후행우세']
    df_col['TYPE_p1_강약'] = np.select(filter_strong_weak, strong_weak_val, default=np.nan)

    df_col['TYPE_p1_강약'][(df_col['bw_corr_p1'].isna())&(df_col['fw_corr_p1'].isna())] = '유의하지않음'

    filter_rank = [df_col['TYPE_p1_강약'].apply(lambda x: x in ["강선행"]),
                   df_col['TYPE_p1_강약'].apply(lambda x: x in ["강선행우세 변경","강선행우세"]),
                   df_col['TYPE_p1_강약'].apply(lambda x: x in ["선행"]),
                   df_col['TYPE_p1_강약'].apply(lambda x: x in ["선행우세 변경","선행우세"]),
                   df_col['TYPE_p1_강약'].apply(lambda x: x in ['유의하지않음','약선행우세 변경','약후행','약선행','약선행우세','후행','강후행']),
                   df_col['TYPE_p1_강약'].apply(lambda x: x in ['동행','강동행','약동행'])]

    rank_num = [1, 2, 3, 4, "-", "동행"]

    df_col['가중치_순위'] = np.select(filter_rank, rank_num, default=np.nan)
    print("05. Pearson 상관 계수 계산하기")
    print(datetime.now().strftime('%H:%M:%S'))

    ##### 가중치 함수 적용
    df_col['fw_corr_p1_abs'] = df_col['fw_corr_p1'].apply(lambda x: abs(x))
    result_rank_test = df_col[['col', 'fw_lag_p', 'fw_corr_p', 'fw_corr_p1_abs', 'TYPE_p', 'fw_lag_p1', 'TYPE_p1', 'TYPE_p1_강약']].copy()
    #result_rank_test['shift_len'] = 0
    result_rank_test.reset_index(inplace=True)

    result_rank00_5 = fs.GetWeightScore_V2(result_rank_test)
    result_rank00_6 = fs.GetScoreResult_V2(result_rank00_5, shift=f)

    ## 각 가중치 별 rank 계산
    result_rank00_6['p2_corr_ranking_w'] = result_rank00_6['TYPE_RSLT_p2'].rank(ascending=False, method='max')

    result_rank_rank_sum = pd.merge(df_col, result_rank00_6, how='left')

    ## 기존 Ranksum 데이터 불러오기(필요 컬럼값 : 'xgb_ranking', 'lasso_ranking', 'corr_ranking', 'ranksum_org')
    rank_org = m_rslt.copy()
    rank_org.rename(columns={'Field':"col"}, inplace=True)
    rank_org = rank_org.sort_values(by=['ranksum'], ascending = True)
    rank_org['rank'] = np.arange(1, len(rank_org)+1)

    bm_res_input = pd.merge(result_rank_rank_sum, rank_org.loc[:,['col','ranksum','rank']], how='left',on='col')
    bm_res_input['p2Ranksum'] = bm_res_input['ranksum'] + bm_res_input['p2_corr_ranking_w'] 

    ## Save result
    bm_res_input.to_csv(path_fs+str(f)+'_pearson_result_2'+today+'.csv', encoding='cp949')


'''
###############
# 최종 결과 저장
###############
'''
## 오전에 수행한 전분기 변수 기준 df_input을 BFfs로 Tagging하여 저장
for input_path in glob.glob(path_done + 'df_input_*'):
    file_name = input_path.split('/')[-1]
    os.rename(input_path, '{}BFfs_{}'.format(path_done, file_name))


print('Fnl result save')
dlp.logger.info('Fnl result save')

shift_len = [20, 80]
df_imp_ti = pd.DataFrame()
for shift in shift_len:
    model_type = ('M+1' if shift == 20 else 'M+4')
    select_var_len = (70 if shift == 20 else 30)
    df_scaled_path = sorted(glob.glob(path_fs+f"{shift}_df_scaled_v{today}.csv"))[0]
    df_scaled = dt.fread(df_scaled_path).to_pandas()
    df_scaled = df_scaled.rename(columns = {'Date' : 'DATE'}).set_index('DATE')
    df_scaled.index = df_scaled.index.strftime('%Y-%m-%d')
    df_pearson = pd.read_csv(path_fs+f'{shift}_pearson_result_2'+today+'.csv', encoding='cp949',index_col = 0)
    feat_comb, df_features = prep.get_feat(df_scaled, df_pearson, var_meta, select_var_len)
    df_scaled.loc[:,df_features.Field.values].to_csv(path_done + 'df_input_{}_v{}.csv'.format(model_type, today))
    ti_temp = dt.fread(path_fs+f'{shift}_df_imp_ti_v'+today+'.csv').to_pandas().rename(columns = {'Date' : 'DATE'}).set_index('DATE')

# create temp df_imp
dt.fread(path_fs+f'{20}_df_imp_ti_v'+today+'.csv')
dt.fread(path_fs+f'{80}_df_imp_ti_v'+today+'.csv')

temp_ti = pd.DataFrame()
temp_ti.to_csv(path_done+'df_imp_ti_v'+today+'.csv')
