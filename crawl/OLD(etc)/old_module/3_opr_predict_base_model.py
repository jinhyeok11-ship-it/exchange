#!/usr/bin/env python
# coding: utf-8

################################################################################################################################################################
#                                                                INFORMER DAILY PREDICTION
################################################################################################################################################################
import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('gluonts==0.11.4')


################################################################################################################################################################
## Packages 
import pandas as pd
import numpy as np
from datetime import datetime
from datetime import date
import sys
import os
import torch
import re
import dlp
import time
import glob
from pandas.tseries.offsets import BDay, DateOffset

import mxnet as mx
from pandas.tseries.offsets import BDay, DateOffset

from gluonts.dataset.common import ListDataset, Dataset
from gluonts.dataset.util import to_pandas
from gluonts.model.deepar import DeepAREstimator
from gluonts.mx.distribution import ZeroInflatedNegativeBinomialOutput, StudentTOutput #likelihood
from gluonts.mx import copy_parameters
from gluonts.mx.model.predictor import GluonPredictor
from gluonts.mx.trainer.learning_rate_scheduler import LearningRateReduction
from gluonts.mx.trainer import Trainer
from gluonts.mx.trainer.callback import Callback
from gluonts.mx.trainer.model_averaging import ModelAveraging, SelectNBestSoftmax, SelectNBestMean
from gluonts.evaluation import Evaluator
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.mx.distribution.neg_binomial import NegativeBinomialOutput
from gluonts.mx.distribution.gaussian import *
from gluonts.mx.distribution.gamma import *

from DeepAR import deepar_util as d_util
from tqdm import tqdm
from pathlib import Path
from gluonts.model.predictor import Predictor

from eyutils.metrics import metric
from eyutils.tools import dotdict
from eyutils.tools import date_target_slice
from eyutils.tools import chgrat_target
import exp1
from exp1.exp_informer import Exp_Informer
from eyai import util as ut
from eyai import DBHelper

from crack_packages import DBOpenCrack
dbh = DBOpenCrack.DBOpenCrack(False)


def import_pickle(file_name):
    import gzip
    import pickle
    with gzip.open(file_name, 'rb') as f:
        df = pickle.load(f)
    return df
    
def get_set_ver(today):
    year = str(today).split('-')[0]
    month = int(str(today).split('-')[1])
    
    if 1 <= month <= 3:
        print(year)
        year = str(int(year) - 1)
        return year + '-12-31'
    elif 4 <= month <= 6:
        return year + '-03-31'
    elif 7 <= month <= 9:
        return year + '-06-30'
    elif 10<= month <= 12:
        return year + '-09-30'

def str_to_datetime(date_str):
    try:
        dt = pd.to_datetime(date_str.replace('v',''))
        return date_str.replace('v','')
    except:
        return None
    
def sample_dataframe(forecast):
    samples = forecast.samples
    ns, h = samples.shape
    dates = pd.date_range(forecast.start_date.to_timestamp(), freq=forecast.freq, periods=h)
    return pd.DataFrame(samples.T, index=dates)
    
## Today 날짜 가져오기 
today = date.today().strftime('%Y-%m-%d')


################################################################################################################################################################

## 예측일자 기준 전 20일 예측 빈 날짜 리스트
## Target 업데이트 날짜 리스트
def check_base_pred_empty(mdl_nm, pred_str_date=today): # hardcoded params
    
    check_str_date = datetime.strftime((datetime.strptime(pred_str_date,'%Y-%m-%d')-BDay(21)),'%Y-%m-%d') # hardcoded params
    pred_end_date_t = datetime.strftime((datetime.strptime(pred_str_date,'%Y-%m-%d')),'%Y%m%d')
    check_str_date_t = datetime.strftime((datetime.strptime(check_str_date,'%Y-%m-%d')),'%Y%m%d')
    check_date_range = pd.date_range(check_str_date_t,pred_end_date_t, freq='B')
    check_date_range = [datetime.strftime(x,'%Y-%m-%d') for x in check_date_range]
    
    base_pred_rslt=dbh.select_from_crack_pred_daily()
    base_pred_rslt=base_pred_rslt[(base_pred_rslt['PRED_DATE']>=check_str_date)&
                                  (base_pred_rslt['PRED_DATE']<pred_str_date)&
                                  (base_pred_rslt['MDL_NM'].str.contains(mdl_nm))]
    base_pred_rslt=base_pred_rslt.sort_values(by=['PRED_DATE','TARGET_DATE'])   
    
    pred_dt=list(base_pred_rslt['PRED_DATE'].drop_duplicates())
    empty_dt=list(set(check_date_range)-set(pred_dt))
    empty_dt.sort()
    
    return empty_dt


db_path = dlp.dataset_paths['DB']+'/data/'
var_path = dlp.dataset_paths['VAR']+'/data/'
set_path = dlp.dataset_paths['SET']+'/data/'
path_bmdl = dlp.dataset_paths['BMDL']+'/data/' #datasets :납사_BaseModel
path_com = dlp.dataset_paths['COMMON']+'/data/' #datasets :납사_ModelCom
path_eda = dlp.dataset_paths['EDA']+'/data/'
path_AI_COMMON = dlp.dataset_paths['AICOMMON'] +'/data/'
path_CRACK_LOCAL = dlp.dataset_paths['CRACK_LOCAL'] +'/data'
path_CRACK_MODEL = dlp.dataset_paths['CRACK_MODEL'] +'/data'
path_target = dlp.dataset_paths['BULKDATA']+'/data/'

sys.path.append(path_com)
sys.path.append(path_bmdl)



################################################################################################################################################################
## Target 업데이트 날짜 리스트
saved_target = dbh.select_from_target_crack() # DB에 저장되어 있는 크랙값(target) 호출

latest_file = sorted(glob.glob(f'{path_target}/CRACK/*/UPDATE/UPDATE_RPA_SHIP_D_*'))[-1] # 가격예측_원장에서 INT_DAILY 파일이 업데이트된 마지막 날짜 (여러개 파일 들여다보는 거로 수정해야 할 수도)
to_update_date = []
to_insert_date = []
if latest_file.split('/')[5][1:] == today:
    data = pd.read_csv(latest_file).sort_values(by='Date')
    latest_date_list = data.Date # 업데이트된 데이터의 날짜를 저장하여 (현재는 전체 날짜를 모두 저장, 일부분만 살펴보고 싶으면 인덱싱해야함)
    to_update_date = saved_target.DATE[saved_target.DATE.isin(latest_date_list)].to_list() # target DB 상 P-Key (DATE)와 비교하여 중복되는 날짜를 update 대상으로 지정
    to_insert_date = list(set(latest_date_list)-set(saved_target.DATE)) # DB에 없는 날짜의 경우, 신규 추가 record로 간주

    
pred_date_list = check_base_pred_empty('INF', today)
pred_date_list = sorted(pred_date_list + to_update_date + to_insert_date)


################################################################################################################################################################
## Model Predict

## Model Setting
count = 1
mdl_version = 'top300_ratio'
sl_list = [10, 20, 30, 40, 50, 60, 70] 

## 결과를 위한 df 생성
all_combine = pd.DataFrame(columns = ['SET_VER_Q', 'TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_VAL'])

## Predict Start
for date in pred_date_list:   

    try:
        for sl in sl_list:
            for i in [0]:

                print(date)

                # set_ver_q 지정
                set_ver_t = get_set_ver(date)
                set_ver = set_ver_t
                set_ver_q = 'v' + set_ver

                ## Iteration Data
                #iter_results = pd.read_csv(f'{path_CRACK_MODEL}/INF_SET_VER3/ITER/iter_results_v2022-09-30_{sl}.csv') #------------------------- 하드 코딩 수정
                iter_results = pd.read_csv(f'{path_CRACK_MODEL}/INF_SET_VER3/ITER/iter_results_{set_ver_q}_{sl}.csv')
                iter_results['iter'] = range(1, 3)
                iter_results = iter_results.iloc[:, 1:]
                iter_results = iter_results.sort_values(by = 'val_loss')[:5]

                print(f'({count}) ################## RATE / {date} / scaler: robust / {mdl_version} START ######################')


                ############################################## 1. Setting ##############################################
                ## Seed 고정 
                seed = 2022
                torch.manual_seed(seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                np.random.seed(seed)

                ## 중간 결과 df 생성
                res_comb = pd.DataFrame(columns = ['SET_VER_Q', 'TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_VAL'])
                idx = int(sl/10)
                len_ = int(10*idx)
                target_shift = 'T'+str(sl)

                ## 결과 저장 경로 
                path_res = f'{path_CRACK_MODEL}/INF_SET_VER3/PREDICT/{set_ver_q}/SHIFT_{sl}/{mdl_version}'  

                ## 데이터 저장 경로 
                data_path = '/datasets/DTS2022000213/data/v' + date + '/TRAIN_TEST_SET/'
                print(data_path)

                ## 모델 저장 경로 
                mdl_path = f'{path_CRACK_MODEL}/INF_CHECK_VER3/ITER/{set_ver_q}/SHIFT_{sl}/{mdl_version}' #------------------------- 하드 코딩 수정

                if not os.path.exists(f'{path_res}/res/'):
                    os.makedirs(f'{path_res}/res/', exist_ok = True)
                if not os.path.exists(f'{path_res}/model_input/'):
                    os.makedirs(f'{path_res}/model_input/', exist_ok = True)

                ############################################## 2. Data Import ##############################################
                ## 모델 데이터 생성 
                all_versions_base = [f.split("/")[-1] for f in glob.glob(data_path+"*")]
                all_versions_float = [x for x in all_versions_base if "float" in x]
                all_versions_rate = [x for x in all_versions_base if "float" not in x and "diff" not in x]

                all_versions = all_versions_rate
                all_versions.sort()

                x_test_sets = [x for x in all_versions if "X" in x]
                x_test_sets.sort()
                x_test_use = [nm for nm in x_test_sets if 'X_'+ mdl_version in nm if nm.split('_')[-1].replace('.csv','') == str(sl)][0]
                x_test = pd.read_csv(data_path+x_test_use)
                x = x_test
                x = x.iloc[:, :31]
                set_ts = x.copy()
                x_date_list = x.Date.tolist()

                # y 데이터 
                crack = dbh.select_from_target_crack()            
                crack = crack.query('DATE in @x_date_list')[['DATE', 'CRACK_CHGRAT' + str(sl)]]

                if (x.shape[0]-crack.shape[0]) == 0:
                    y = crack
                else:
                    y = crack.append(crack.iloc[-(x.shape[0]-crack.shape[0]):, :]) 
                y.DATE = x.Date.values 
                y.columns = ['Date', f'CRACK_{sl}']

                res_y = y.copy()
                col = []
                col.extend(set_ts.columns[:31])
                col.append(res_y.columns[-1])
                set_ts.reset_index(inplace=True, drop=True)
                input_res = res_y.merge(set_ts, on = 'Date')
                input_res = input_res[col]
                input_res.rename(columns={'Date':'date'},inplace=True)
                #print(input_res)

                print('    MDL_VERSION : ', mdl_version, 'SHIFT : ', sl)
                print('    X DATA : ', x_test_use)
                #print('    Y DATA : ', y_test_use)


                ############################################## 3. Model Parameter ##############################################
                args = dotdict()

                args.model = 'informer' # model of experiment, options: [informer, informerstack, informerlight(TBD)]
                args.data = 'custom' # data
                args.scale = False
                args.inverse = True
                args.features = 'MS' # forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate
                args.target = f'CRACK_{sl}' # target feature in S or MS task
                args.freq = 'd' # freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h
                args.pred_len = len_ # prediction sequence length
                train_pred_len = args.pred_len

    #             args.n_heads = 8
    #             args.seq_len = 180
    #             args.label_len = 10
    #             args.batch_size = 20
    #             args.dropout = 0.05

                args.n_heads = iter_results.query('sl==@sl').reset_index().n_head[i]
                args.seq_len = iter_results.query('sl==@sl').reset_index().seq_len[i]
                args.label_len = iter_results.query('sl==@sl').reset_index().label_len[i]
                args.batch_size = iter_results.query('sl==@sl').reset_index().batch[i]
                args.dropout = iter_results.query('sl==@sl').reset_index().dropout[i]

                args.enc_in = 31 # encoder input size
                args.dec_in = 31 # decoder input size
                args.c_out = 31 # output size
                args.factor = 5 # probsparse attn factor
                args.d_model = 256 # dimension of model
                args.e_layers = 4 # num of encoder layers
                args.d_layers = 2 # num of decoder layers
                args.d_ff = 1024 # dimension of fcn in model
                args.dropout = 0.05 # dropout
                args.attn = 'prob' # attention used in encoder, options:[prob, full]
                args.embed = 'timeF' # time features encoding, options:[timeF, fixed, learned]
                args.activation = 'gelu' # activation
                args.distil = True # whether to use distilling in encoder
                args.output_attention = True # whether to output attention in ecoder
                args.mix = True
                args.padding = 0
                args.learning_rate = 0.001
                args.loss = 'mse'
                args.lradj = 'type1'
                args.use_amp = False # whether to use automatic mixed precision training
                args.num_workers = 0
                args.itr = 1
                args.train_epochs = 50
                args.patience = 10
                args.des = 'exp'
                args.use_gpu = True if torch.cuda.is_available() else False
                args.gpu = 0
                args.use_multi_gpu = False
                args.devices = '0,1,2,3'
                args.detail_freq = args.freq

                args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

                if args.use_gpu and args.use_multi_gpu:
                    args.devices = args.devices.replace(' ','')
                    device_ids = args.devices.split(',')
                    args.device_ids = [int(id_) for id_ in device_ids]
                    args.gpu = args.device_ids[0]

                ## Input Data
                test_data = 'fcst_'+str(sl)+'_top30_chgrat_ts_test.csv'
                pred_period = len_
                args.pred_len = len_
                args.data_path = test_data
                args.freq = 'd'
                args.checkpoints = f'{mdl_path}/checkpoints/' # location of model checkpoints
                args.root_path = f'{path_res}/model_input/' # root path of data file

                ############################################## 4. Model Implement ##############################################
                setting = '{}_nh{}_sl{}_ll{}_bs{}_dr{}_itr{}_{}_{}'.format(
                    args.model, args.n_heads, args.seq_len, args.label_len, args.batch_size, args.dropout, 
                    i+1, set_ver_q, sl) #------------------------- 하드 코딩 수정

                Exp = Exp_Informer
                exp = Exp(args)

                path_join = os.path.join(path_CRACK_MODEL, 'INF_CHECK_VER3', 'ITER', set_ver_q, f'SHIFT_{sl}', mdl_version) + '/checkpoints/' + setting

                for folder in [path_join]:
                    try:
                        os.mkdir(folder)
                    except FileExistsError as e:
                        print(e)

                input_ts = input_res.copy()
                input_ts.sort_values(by=['date'], inplace=True, ignore_index=True)
                input_ts = input_ts[input_ts.date < date]

                ts = input_ts.iloc[-1500:,:] if idx >= 3 else input_ts.iloc[-args.seq_len-args.pred_len-args.pred_len:,:]
                ts.to_csv(args.root_path+test_data, index=False)
                pred_ = exp.predict_daily(setting, True)[0]
                date_ = (pd.to_datetime(ts[-len_:]['date'])+BDay(len_)).astype(str).reset_index(drop = True)
                pred_res = pd.DataFrame(pred_[0,:,-1], columns = ['PRED_VAL'])
                pred_res['PRED_DATE'] = date
                pred_res['PRED_TARGET_DATE'] = date_
                print(date_)
                pred_res['PRED_TARGET_POINT'] = target_shift
                pred_res['VERSIONS'] = mdl_version
                pred_res['TARGET'] = 'RATE'
                pred_res['SET_VER_Q'] = set_ver_q

                res_comb = pd.concat([res_comb, pred_res])
                all_combine = pd.concat([all_combine, pred_res])


            print("    Result Shape : ", np.shape(res_comb))
            print("    ======================================================================")

            count += 1
            torch.cuda.empty_cache()

        print(f'    ################## {date} / {mdl_version} DONE ######################')
    

    except:
        print("Data doesn't existed")


################################################################################################################################################################
## 예측값 Conversion

try: # 앞에서 데이터가 안떨어졌을 경우 일단 패스 처리 -> 앙상블에서 ffil함 
    
    all_combine_cp = all_combine.copy()
    all_combine_cp['TARGET_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in all_combine_cp.PRED_TARGET_DATE]
    all_combine_cp['PRED_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in all_combine_cp.PRED_DATE]

    ## 분기 별 순서 리스트업 
    dd_df = []
    for yyyy_mm in [d[:-3] for d in pd.date_range(start='2020-01-01', end='2200-12-31', freq='M').strftime('%Y-%m-%d')]:
        for mm in ['_1H', '_2H']:
            result = yyyy_mm + mm
            dd_df.append(result)
            del mm, result
        del yyyy_mm

    dd_df = pd.DataFrame({'dd': dd_df})
    dd_df['df'] = dd_df.index+1

    all_combine_cp['DATE_DIF'] = all_combine_cp['PRED_TARGET_POINT'].apply(lambda x: int(x[1:]))
    all_combine_cp['DATE_DIF'] = all_combine_cp['DATE_DIF'].astype(int)

    ## Crack Data
    crack = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']]
    crack.columns = ['DATE', 'Crack']
    crack.DATE = pd.to_datetime(crack.DATE)

    crack_df = pd.DataFrame()
    crack_df['DATE'] = pd.bdate_range(start='2015-01-01', end=today, freq='B').strftime('%Y-%m-%d').to_list()
    crack_df.DATE = pd.to_datetime(crack_df.DATE)

    crack = pd.merge(crack_df, crack, how='left')
    crack = crack.fillna(method='ffill')
    df_crack = crack.copy()
    df_crack.columns = ['PRED_TARGET_DATE', 'TRUE_CRACK']
    df_crack['PRED_TARGET_DATE'] = df_crack['PRED_TARGET_DATE'].astype(str)

    all_combine_cp['RATE_OG_DT'] = pd.to_datetime(all_combine_cp['PRED_TARGET_DATE']) - all_combine_cp['DATE_DIF'].apply(lambda x: BDay(int(x)))
    all_combine_cp['RATE_OG_DT'] = all_combine_cp['RATE_OG_DT'].astype(str)
    all_combine_cp = pd.merge(all_combine_cp, df_crack.rename(columns={'PRED_TARGET_DATE': 'RATE_OG_DT', 'TRUE_CRACK': 'RATE_OG_CRACK_VAL'}), on=['RATE_OG_DT'], how='left')
    all_combine_cp = pd.merge(all_combine_cp, df_crack, on=['PRED_TARGET_DATE'], how='left')
    all_combine_cp = pd.merge(all_combine_cp, dd_df.rename(columns={'dd': 'PRED_HALF_MONTH', 'df': 'pred_half_num'}), on=['PRED_HALF_MONTH'], how='left')
    all_combine_cp = pd.merge(all_combine_cp, dd_df.rename(columns={'dd': 'TARGET_HALF_MONTH', 'df': 'target_half_num'}), on=['TARGET_HALF_MONTH'], how='left')
    all_combine_cp['use_yn'] = all_combine_cp.target_half_num - all_combine_cp.pred_half_num

    ## PRED_VAL_CONVERT
    lst_ind = all_combine_cp[(all_combine_cp.TARGET == 'RATE') & (all_combine_cp.DATE_DIF > 0)].index
    all_combine_cp['PRED_VAL_CONVERT'] = all_combine_cp['PRED_VAL'].copy()
    all_combine_cp.loc[lst_ind, 'PRED_VAL_CONVERT'] = (1 + all_combine_cp.PRED_VAL) * all_combine_cp.RATE_OG_CRACK_VAL
    all_combine_cp.PRED_VAL_CONVERT = all_combine_cp.PRED_VAL_CONVERT.astype('float')
    all_combine_cp.PRED_VAL = all_combine_cp.PRED_VAL.astype('float')
    all_combine_cp = all_combine_cp.groupby(['SET_VER_Q', 'TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_HALF_MONTH', 'TARGET_HALF_MONTH', 'use_yn']).mean()[['PRED_VAL', 'PRED_VAL_CONVERT']].reset_index()

    all_combine_cp['MDL_ID'] = all_combine_cp.SET_VER_Q + all_combine_cp.VERSIONS
    all_combine_cp['MDL_NM'] = 'INF'
    all_combine_cp['SET_VER'] = all_combine_cp.SET_VER_Q
    all_combine_cp['TYPE_NM'] = all_combine_cp.VERSIONS
    all_combine_cp['TARGET_PERIOD'] = all_combine_cp.use_yn
    all_combine_cp['CRACK_VAL'] = all_combine_cp.PRED_VAL_CONVERT
    all_combine_cp['TARGET_DATE'] = all_combine_cp.PRED_TARGET_DATE
    all_combine_cp['TARGET_HALF_M'] = all_combine_cp.TARGET_HALF_MONTH
    all_combine_cp['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

    all_combine_cp = all_combine_cp[['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD', 'TARGET_DATE', 'TARGET_HALF_M', 'PRED_VAL', 'CRACK_VAL', 'PRED_TARGET_POINT', 'UPDATE_DATE']]

    # 예측값 DB INSERT
    dbh.insert_into_crack_pred_daily(all_combine_cp)
    ## 확인
    dbh.select_from_crack_pred_daily().tail(20)
except:
    print("Data doesn't existed")


################################################################################################################################################################
#                                                                DEEPAR DAILY PREDICTION
################################################################################################################################################################



################################################################################################################################################################
## Target 업데이트 날짜 리스트
saved_target = dbh.select_from_target_crack() # DB에 저장되어 있는 크랙값(target) 호출

latest_file = sorted(glob.glob(f'{path_target}/CRACK/*/UPDATE/UPDATE_RPA_SHIP_D_*'))[-1] # 가격예측_원장에서 INT_DAILY 파일이 업데이트된 마지막 날짜 (여러개 파일 들여다보는 거로 수정해야 할 수도)
to_update_date = []
to_insert_date = []
if latest_file.split('/')[5][1:] == today:
    data = pd.read_csv(latest_file).sort_values(by='Date')
    latest_date_list = data.Date # 업데이트된 데이터의 날짜를 저장하여 (현재는 전체 날짜를 모두 저장, 일부분만 살펴보고 싶으면 인덱싱해야함)
    to_update_date = saved_target.DATE[saved_target.DATE.isin(latest_date_list)].to_list() # target DB 상 P-Key (DATE)와 비교하여 중복되는 날짜를 update 대상으로 지정
    to_insert_date = list(set(latest_date_list)-set(saved_target.DATE)) # DB에 없는 날짜의 경우, 신규 추가 record로 간주


pred_date_list = check_base_pred_empty('DAR', today)
pred_date_list = sorted(pred_date_list + to_update_date + to_insert_date)


################################################################################################################################################################
## Model Predict

## Model Setting
mdl_version = 'top300_top30'
sl_list = [10, 20, 30, 40, 50, 60,70]
TARGET = 'RATE'
target_nm='CRACK'

## 결과 저장을 위한 df 생성
all_combine = pd.DataFrame(columns = ['TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_VAL'])

for date in pred_date_list:
    try:
        print(date)
    
        ## date에 대한 set version 설정 
        set_ver_t = get_set_ver(date)
        set_ver = set_ver_t
        set_ver_q = 'v' + set_ver

        for sl in sl_list:
            ############################################## 1. Setting ##############################################
            #iter_results = pd.read_csv(f'{path_CRACK_MODEL}/DAR_SET_VER2/ITER/iter_results_' + 'v2021-03-31' '_' + str(sl) + '.csv') #----------------------- 하드 코드 수정 
            iter_results = pd.read_csv(f'{path_CRACK_MODEL}/DAR_SET_VER3/ITER/iter_results_' + set_ver_q + '_' + str(sl) + '.csv') 
            settings = iter_results.sort_values(by='mse')[:5].setting

            for setting in settings:
                print(f'Test Model : {setting}')
                
                res_comb = pd.DataFrame(columns = ['TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_VAL'])
                idx = int(sl/10)
                len_ = int(10*idx)
                target_shift = 'T'+str(sl)

                ## 결과 저장 경로 
                predict_path_res = f'{path_CRACK_MODEL}/DAR_SET_VER3/PREDICT/{set_ver_q}/SHIFT_{sl}/{mdl_version}'
                ## 모델 저장 경로 
                mdl_path = f'{path_CRACK_MODEL}/DAR_CHECK_VER3/ITER/{set_ver_q}/SHIFT_{sl}' #----------------------- 하드 코드 수정

                ############################################## 2. Data Import ##############################################
                ## 데이터 저장 경로 
                data_path = '/datasets/DTS2022000213/data/v' + date + '/TRAIN_TEST_SET/'
                print(data_path)
                
                if not os.path.exists(predict_path_res):
                    os.makedirs(predict_path_res, exist_ok = True)
                if not os.path.exists(f'{predict_path_res}/model_input/'):
                    os.makedirs(f'{predict_path_res}/model_input/', exist_ok = True)

                all_versions_base = [f.split("/")[-1] for f in glob.glob(data_path+"/*")]
                all_versions_float = [x for x in all_versions_base if "float" in x]
                all_versions_rate = [x for x in all_versions_base if "float" not in x]
                all_versions = all_versions_float if TARGET == 'FLOAT' else all_versions_rate
                all_versions.sort()
                
                x_test_sets = [x for x in all_versions if "X" in x]
                x_test_sets.sort()
                
                x_test_use = [nm for nm in x_test_sets if 'X_'+mdl_version in nm if nm.split('_')[-1].replace('.csv','') == str(sl)][0]
                
                x_test = pd.read_csv(data_path+x_test_use)
                x = x_test
                x = x.iloc[:, :31]
                set_ts = x.copy()
                x_date_list = x.Date.tolist()

                ## y데이터 
                crack = dbh.select_from_target_crack()            
                crack = crack.query('DATE in @x_date_list')[['DATE', 'CRACK_CHGRAT' + str(sl)]]

                if (x.shape[0]-crack.shape[0]) == 0:
                    y = crack
                else:
                    y = crack.append(crack.iloc[-(x.shape[0]-crack.shape[0]):, :]) 

                y.DATE = x.Date.values 
                y.columns = ['Date', f'CRACK']

                res_y = y.copy()
                col = []
                col.extend(set_ts.columns)
                col.append(res_y.columns[-1])
                set_ts.reset_index(inplace=True, drop=True)
                input_res = res_y.merge(set_ts, on = 'Date')
                input_res = input_res[col]
                input_res.rename(columns={'Date':'date'},inplace=True)

                print('MDL_VERSION : ', mdl_version, 'SHIFT : ', sl)
                print('X DATA : ', x_test_use)

                ############################################## 3. Model Implement ##############################################
                predictor = Predictor.deserialize(Path(mdl_path+'/checkpoints/'+setting))
                print(setting)

                input_ts = input_res.copy()
                input_ts.sort_values(by=['date'], inplace=True, ignore_index=True)
                input_ts = input_ts[input_ts.date < date]
                input_ts = input_ts.set_index("date", drop=False)

                full_median = pd.DataFrame()
                ff = pd.DataFrame()
                pred_period = len_
                test_data = ListDataset(
                    [{"start": input_ts.index[0], "target": input_ts.CRACK[:], }],
                    freq = "B"
                )

                entry = next(iter(test_data))
                test_series = to_pandas(entry)

                forecast_it, ts_it = make_evaluation_predictions(
                    dataset=test_data,  # test dataset
                    predictor=predictor,  # predictor
                    num_samples=2000,  # number of sample paths we want for evaluation
                )

                forecasts = list(forecast_it)
                tss = list(ts_it)
                ts_entry = tss[0]
                forecast_entry = forecasts[0]

                ## output
                forecast=pd.DataFrame(sample_dataframe(forecast_entry))
                forecast=forecast[:]

                daily_med = []
                median=np.median(forecast, axis = 1)        
                aa = pd.DataFrame(list(zip(forecast.index.tolist(), median)))
                for ii in range(len(aa)):
                    aa[aa[0] == ii]
                    daily_med.append(aa.loc[ii, 1])

                date_ = (pd.to_datetime(input_ts[-len_:]['date'])+(BDay(len_))).astype(str).reset_index(drop = True)
                ff2 = pd.DataFrame(daily_med, index = [date_]).reset_index()
                ff2.columns = ['PRED_TARGET_DATE', 'PRED_VAL']
                print(ff2.PRED_TARGET_DATE)
                ff2['PRED_DATE'] = date
                ff2['PRED_TARGET_POINT'] = target_shift
                ff2['VERSIONS'] = 'top300'
                ff2['TARGET'] = 'RATE'
                ff2['SET_VER_Q'] = set_ver_q
                res_comb = pd.concat([res_comb, ff2])
                all_combine = pd.concat([all_combine, ff2])

            print("======================================================================")
        
    except:
        print("Data doesn't existed")


################################################################################################################################################################
## 예측값 Conversion
try: # 앞에서 데이터가 안떨어졌을 경우 일단 패스 처리 -> 앙상블에서 ffil함 
    
    all_combine_cp = all_combine.copy()
    all_combine_cp['TARGET_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in all_combine_cp.PRED_TARGET_DATE]
    all_combine_cp['PRED_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in all_combine_cp.PRED_DATE]

    ## 분기 별 순서 리스트업 
    dd_df = []
    for yyyy_mm in [d[:-3] for d in pd.date_range(start='2020-01-01', end='2200-12-31', freq='M').strftime('%Y-%m-%d')]:
        for mm in ['_1H', '_2H']:
            result = yyyy_mm + mm
            dd_df.append(result)
            del mm, result
        del yyyy_mm

    dd_df = pd.DataFrame({'dd': dd_df})
    dd_df['df'] = dd_df.index+1

    all_combine_cp['DATE_DIF'] = all_combine_cp['PRED_TARGET_POINT'].apply(lambda x: int(x[1:]))
    all_combine_cp['DATE_DIF'] = all_combine_cp['DATE_DIF'].astype(int)

    ## Crack Data
    crack = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']]
    crack.columns = ['DATE', 'Crack']
    crack.DATE = pd.to_datetime(crack.DATE)

    crack_df = pd.DataFrame()
    crack_df['DATE'] = pd.bdate_range(start='2015-01-01', end=today, freq='B').strftime('%Y-%m-%d').to_list()
    crack_df.DATE = pd.to_datetime(crack_df.DATE)

    crack = pd.merge(crack_df, crack, how='left')
    crack = crack.fillna(method='ffill')
    df_crack = crack.copy()
    df_crack.columns = ['PRED_TARGET_DATE', 'TRUE_CRACK']
    df_crack['PRED_TARGET_DATE'] = df_crack['PRED_TARGET_DATE'].astype(str)

    all_combine_cp['RATE_OG_DT'] = pd.to_datetime(all_combine_cp['PRED_TARGET_DATE']) - all_combine_cp['DATE_DIF'].apply(lambda x: BDay(int(x)))
    all_combine_cp['RATE_OG_DT'] = all_combine_cp['RATE_OG_DT'].astype(str)
    all_combine_cp = pd.merge(all_combine_cp, df_crack.rename(columns={'PRED_TARGET_DATE': 'RATE_OG_DT', 'TRUE_CRACK': 'RATE_OG_CRACK_VAL'}), on=['RATE_OG_DT'], how='left')
    all_combine_cp = pd.merge(all_combine_cp, df_crack, on=['PRED_TARGET_DATE'], how='left')
    all_combine_cp = pd.merge(all_combine_cp, dd_df.rename(columns={'dd': 'PRED_HALF_MONTH', 'df': 'pred_half_num'}), on=['PRED_HALF_MONTH'], how='left')
    all_combine_cp = pd.merge(all_combine_cp, dd_df.rename(columns={'dd': 'TARGET_HALF_MONTH', 'df': 'target_half_num'}), on=['TARGET_HALF_MONTH'], how='left')
    all_combine_cp['use_yn'] = all_combine_cp.target_half_num - all_combine_cp.pred_half_num

    ## PRED_VAL_CONVERT
    lst_ind = all_combine_cp[(all_combine_cp.TARGET == 'RATE') & (all_combine_cp.DATE_DIF > 0)].index
    all_combine_cp['PRED_VAL_CONVERT'] = all_combine_cp['PRED_VAL'].copy()
    all_combine_cp.loc[lst_ind, 'PRED_VAL_CONVERT'] = (1 + all_combine_cp.PRED_VAL) * all_combine_cp.RATE_OG_CRACK_VAL
    all_combine_cp.PRED_VAL_CONVERT = all_combine_cp.PRED_VAL_CONVERT.astype('float')
    all_combine_cp.PRED_VAL = all_combine_cp.PRED_VAL.astype('float')
    all_combine_cp = all_combine_cp.groupby(['SET_VER_Q', 'TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_HALF_MONTH', 'TARGET_HALF_MONTH', 'use_yn']).mean()[['PRED_VAL', 'PRED_VAL_CONVERT']].reset_index()

    all_combine_cp['MDL_ID'] = all_combine_cp.SET_VER_Q + all_combine_cp.VERSIONS
    all_combine_cp['MDL_NM'] = 'DAR'
    all_combine_cp['SET_VER'] = all_combine_cp.SET_VER_Q
    all_combine_cp['TYPE_NM'] = all_combine_cp.VERSIONS
    all_combine_cp['TARGET_PERIOD'] = all_combine_cp.use_yn
    all_combine_cp['CRACK_VAL'] = all_combine_cp.PRED_VAL_CONVERT
    all_combine_cp['TARGET_DATE'] = all_combine_cp.PRED_TARGET_DATE
    all_combine_cp['TARGET_HALF_M'] = all_combine_cp.TARGET_HALF_MONTH
    all_combine_cp['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

    all_combine_cp = all_combine_cp[['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD', 'TARGET_DATE', 'TARGET_HALF_M', 'PRED_VAL', 'CRACK_VAL', 'PRED_TARGET_POINT', 'UPDATE_DATE']]

    ## 예측값 DB INSERT
    dbh.insert_into_crack_pred_daily(all_combine_cp)

    ## 확인
    dbh.select_from_crack_pred_daily().tail(20)
    
except:
    print("Data doesn't existed")







