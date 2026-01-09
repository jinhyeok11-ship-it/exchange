import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('gluonts==0.11.4')

###
print(subprocess.call(['pip','freeze']))

import pandas as pd
from pandas.tseries.offsets import BDay, DateOffset
import numpy as np
from datetime import datetime

import sys
import os
import dlp
import glob
import shutil
import io

import torch
from exp1.exp_informer import Exp_Informer # Informer 
import mxnet as mx
from eyutils.tools import dotdict
from gluonts.dataset.common import ListDataset, Dataset
from gluonts.model.deepar import DeepAREstimator
from gluonts.mx.distribution import StudentTOutput 
from gluonts.mx.trainer.learning_rate_scheduler import LearningRateReduction
from gluonts.mx.trainer import Trainer
from gluonts.mx.trainer.callback import Callback
from gluonts.mx.trainer.model_averaging import ModelAveraging, SelectNBestMean 
from gluonts.evaluation.backtest import make_evaluation_predictions
from pathlib import Path
from gluonts.model.predictor import Predictor

from gluonts.mx import copy_parameters
from gluonts.mx.model.predictor import GluonPredictor


# DB 함수
from crack_packages import DBOpenCrack
dbh = DBOpenCrack.DBOpenCrack(True, 'RECENT')



##########################################################################################################################################
###                                                              사용함수                                                               ###
##########################################################################################################################################



def get_set_ver_q(pred_date):
    '''
    특정 예측일에 활용할 모델 버전 리턴
    
        (예측일이 포함되는 분기의 마지막 날로 모델명이 지정되어 있음)
        e.g. 예측일: 2022-12-25 (2022_4Q)--> 사용 모델 버전: v2022-12-31
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
        Returns:
            str: v{YYYY-mm-dd}
    '''
    year = pred_date.split('-')[0]
    month = int(pred_date.split('-')[1])
    
    if 1 <= month <= 3:
        return f'v{year}-03-31'
    elif 4 <= month <= 6:
        return f'v{year}-06-30'
    elif 7 <= month <= 9:
        return f'v{year}-09-30'
    elif 10<= month <= 12:
        return f'v{year}-12-31'
    
    
def target_period_list(pred_date, target_half_m_lst):
    '''
    예측 일자 기준 예측 반월의 TARGET_HALF_M_INDEX 생성
    
        TARGET_HALF_M이 예측일자가 속한 반월보다 INDEX 반월 뒤
        일별예측 시, 예측시점 바로 다음날 부터 최대 70일 예측값 생성되지만
        최종적으로는 예측시점이 속한 반월의 바로 다음 반월부터 6개 반월 예측값이 생성되어야 함
        
        반월 예측값 생성 시, 인덱스 기준으로 1~6인 반월의 일별 예측값만을 가지고 반월예측값을 생성하게 됨
        
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
            target_half_m_lst: 예측 시점에서 예측한 각각의 예측값이 속한 반월 (ex. 2023-01_1H)
        Returns:
            list
    '''
    pred_half_m = pred_date[:-3]+'_1H' if pred_date[-2:]<'16' else pred_date[:-3]+'_2H'
    period = 0.0 if (target_half_m_lst[0] == pred_half_m) else 1.0
    target_period = []
    for target_half_m in sorted(set(target_half_m_lst)):
        target_period += [period]*target_half_m_lst.count(target_half_m)
        period += 1
    return target_period  


def crack_daily_pred_date_list(mdl_nm, today=datetime.today().strftime('%Y-%m-%d'), check_days=20):
    '''
    예측 일자 리스트 생성 (* Working days 기준)
    
        check_days일 이전 부터 오늘까지 날짜들 중, 일별 예측값이 DB에 적재되지 않은 날짜와 
        예측값이 DB 적재된 이후에 Target 데이터가 업데이트 된 날짜의 리스트를 리턴
        
        예측값 업데이트 이후에 타겟값이 다시 업데이트 되었다면,
        타겟이 업데이트 된 그 시점부터 오늘까지의 날짜를 리스트에 모두 포함
        (날짜별 타겟 데이터를 누적하여 일별예측모델 인풋으로 사용하기 때문)
    
        Args:
            mdl_nm(str): 예측 모델 명 ('INF' or 'DAR')
            today(str): YYYY-mm-dd, 오늘 날짜 (default - 시스템 날짜)
            check_days(int): 예측값 업데이트 날짜와 타겟 업데이트 날짜를 비교할 구간
                                ex) 최근 20일 데이터 비교 check_days = 20                          
       Returns:   
            list
    '''
    
    print('aaaa')
    # Target 데이터에서 DATE과 그 시점 데이터가 업데이트된 UPDATE_DATE 컬럼 가져와 데이터 프레임 생성
    target_crack = dbh.select_from_target_crack()
    df_target_update = target_crack[['DATE', 'UPDATE_DATE']].rename(columns={'UPDATE_DATE':'TARGET_UPDATE_DATE'}) 
    print('aaaa')
    
    # Daily 예측 데이터 DATE과 그 시점 예측값이 업데이트된 UPDATE_DATE 데이터 프레임 생성
    base_pred_rslt = dbh.select_from_crack_pred_daily()
    df_pred_update = base_pred_rslt[base_pred_rslt.MDL_NM.str.contains(mdl_nm)][['PRED_DATE', 'UPDATE_DATE']] # 모델별
    df_pred_update = df_pred_update.rename(columns={'PRED_DATE':'DATE', 'UPDATE_DATE':'PRED_UPDATE_DATE'}).drop_duplicates().reset_index(drop=True) 
    print('aaaa')
    
    # DB에 얘측값 존재하는 최초 날짜부터 오늘까지 working days 데이터 프레임 생성
    df_date_compared = pd.DataFrame(pd.bdate_range(start=base_pred_rslt.PRED_DATE.tolist()[0], end=today).strftime('%Y-%m-%d'), columns=['DATE'])
    print('aaaa')
    
    # 위에서 만든 working days 데이터 프레임 날짜를 기준으로 Target update date 데이터 프레임과 Daily 예측값 update date 데이터 프레임을 merge
    df_date_compared = pd.merge(df_date_compared, df_target_update, on='DATE', how='left')
    df_date_compared = pd.merge(df_date_compared, df_pred_update, on='DATE', how='left')
    print('aaaa')

    # 예측값이 없는 (PRED_UPDATE_DATE이 nan인) dates list 생성
    no_pred_dates = df_date_compared[df_date_compared.PRED_UPDATE_DATE.isna()].DATE.tolist()
    print('aaaa')
    
    if len(no_pred_dates)>0:
        print(f"!!! THERE IS NO PREDICTION RESULT ON {no_pred_dates} !!!")
    
    # nan을 포함한 row를 제거하고 (예측값 없는 예측일자 row), 예측값이 채워진 이후에 타겟값이 업데이트 된 날짜 list 생성
    df_date_compared = df_date_compared.dropna().tail(check_days).reset_index(drop=True)  # tail(20)  -> 최근 20일 데이터만 확인 
    update_dates = [df_date_compared.DATE[i] for i in range(len(df_date_compared)) \
                    if df_date_compared.PRED_UPDATE_DATE[i] < df_date_compared.TARGET_UPDATE_DATE[i]]
    print('aaaa')
    
    # 예측값 생성 이후에 타겟 데이터가 업데이트 된 최초 날짜부터 오늘까지 날짜들에 대해서 예측값을 다시 생성해야 함
    if len(update_dates)>0:
        print(f"!!! TARGET DATA ARE UPDATED ON {update_dates[0]} IN {check_days} DAYS !!!")
        update_dates = pd.bdate_range(update_dates[0], today).strftime('%Y-%m-%d').tolist()
        print('aaaa if')
    print('aaaa')


    # 위에서 생성된 두 리스트에 포함된 날짜 list (오늘 새롭게 예측값을 채워 넣어야 하는 날짜들)
    pred_date_list = sorted(list(set(no_pred_dates+update_dates)))
    print('aaaa')
    
    print(pred_date_list)
    
    return pred_date_list


def create_input_data(pred_date, path_CRACK_VAR, mdl_nm, sl):
    '''
    일별 예측 시, 각 모델에 인풋으로 들어갈 데이터 생성
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
            path_CRACK_VAR(str): 전처리 이후 생성된 일별 데이터 저장 경로
                                 (dlp.dataset_paths['CRACK_VAR'], /datasets/DTS2022000213)
            mdl_nm(str): 예측 모델 명 ('INF' or 'DAR')
            sl(int): 타겟 길이 (10, 20, ..., 70)
        Returns:
            pandas.DataFrame
    '''
    today = datetime.today().strftime('%Y-%m-%d')
    set_ver_q = get_set_ver_q(pred_date)
    target_from_db = True
    
    path_data_saved = f'{path_CRACK_VAR}/v{pred_date}/TRAIN_TEST_SET/' # 데이터가 저장된 경로 
    all_version_data = sorted([f.split("/")[-1] for f in glob.glob(path_data_saved+"*")]) # 데이터 경로 내 데이터 파일 리스트

    if mdl_nm == 'INF': 
        var_ver = 'top30_ratio_CRACK'
        input_files = sorted([data for data in all_version_data if var_ver in data])

        # Target에 따라 Input Data 조정 (Only for INFORMER)
        seq_len = 180
        input_len = 1500 if sl >30 else seq_len+ (2*sl)
        input_data = pd.DataFrame(pd.bdate_range(end=pred_date, periods=input_len).strftime('%Y-%m-%d'), columns=['Date']) # working days 틀

    if mdl_nm == 'DAR': 
        var_ver = 'top30_CRACK'
        input_files = sorted([data for data in all_version_data if var_ver in data])
        input_data = pd.DataFrame(pd.bdate_range(start='2015-01-01', end=pred_date).strftime('%Y-%m-%d'), columns=['Date']) # working days 틀


    # 조건(타겟 시퀀스 길이)에 맞는 X데이터 가지오기
    X_input = pd.read_csv(path_data_saved + input_files[int(sl/10-1)])
    print('****************************** X DATA INFORMATION ******************************')
    print(X_input.shape, X_input.info())
    X_input = X_input[X_input.columns[:31]] # 변수 30개만 사용 

    # 가져온 데이터 저장 (이슈 발생 시 확인 용)
    imported_data_dir = f'{path_CRACK_MODEL}/{set_ver_q}/PRED/{pred_date}/{today}/imported_data/'
    if not os.path.exists(imported_data_dir):
        os.makedirs(imported_data_dir, exist_ok=True)
    X_input.to_csv(imported_data_dir+f'{mdl_nm}_{var_ver}_imported_X_{set_ver_q}_{pred_date}_{sl}.csv ', index=False)

    # Crack 변화율  가져오기 
    if target_from_db: # y 값을 DB에서 불러오는 경우
        y_input = dbh.select_from_target_crack()[['DATE', f'CRACK_CHGRAT{str(sl)}']] # Crack 데이터 
        y_input.rename(columns={'DATE': 'Date', f'CRACK_CHGRAT{str(sl)}': 'CRACK'}, inplace=True)
    else: # 아직은 절대값만 해당
        y_input = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']] # Crack 데이터 
        y_input.rename(columns={'DATE': 'Date', 'CRACK_VAL': 'CRACK'}, inplace=True)


    input_data = pd.merge(input_data, X_input, on='Date', how='left')
    input_data = pd.merge(input_data, y_input, on='Date', how='left')
    input_data.fillna(method='ffill', inplace=True)
    input_data.rename(columns={'Date':'date'},inplace=True)

    print(f'================ "{mdl_nm} T{sl}" INPUT DATA --> {var_ver} ver. ================\n',
          f'\n                          INPUT DATA SHAPE: {input_data.shape}                  \n',
        '\n================================================================================')
    
    return input_data



def inf_args(set_ver_q, pred_date, sl):
    '''
    Informer Parameter 셋팅

        Informer의 경우 고정 parameter로 iter 1번 실행
        (주요 Parameter: n_heads, seq_len, label_len, batch_size, dropout)
        
        Args:
            sl(int): 타겟 시퀀스 길이 (10, 20, ..., 70)
        Returns:
            dotdict
    '''
    args = dotdict()

    args.model = 'informer' # model of experiment, options: [informer, informerstack, informerlight(TBD)]
    args.data = 'custom' # data
    args.scale = False
    args.inverse = True
    args.features = 'MS' # forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate
    args.target = 'CRACK' #f'CRACK_{sl}' # target feature in S or MS task
    args.freq = 'b' # freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h
    args.pred_len = sl # prediction sequence length

    # 주요 Parameter
    args.n_heads = 8
    args.seq_len = 180
    args.label_len = 10
    args.batch_size = 20
    args.dropout = 0.05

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

    pred_period = sl
    args.pred_len = sl
    args.data_path = f'INF_top30_ratio_model_input_{set_ver_q}_{pred_date}_{sl}.csv'
    args.freq = 'b'
    
    return args



def inf_crack_daily_pred(pred_date, path_CRACK_VAR, path_CRACK_MODEL, 
                             today=datetime.today().strftime('%Y-%m-%d')):
    '''
    Informer 모델 일별 예측 결과 생성 - T10~70 모델의 결과 모두 포함
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
            path_CRACK_VAR(str): 전처리 이후 생성된 일별 데이터 저장 경로
                                 (dlp.dataset_paths['CRACK_VAR'], /datasets/DTS2022000213)
            path_CRACK_MODEL(str): 예측 시점에서 사용할 모델이 저장된 경로 (model checkpoint, setting 값 적재)
                                   (dlp.dataset_paths['CRACK_MODEL'], '/datasets/DTS2022000269')
            today(str): YYYY-mm-dd (예측 시점과 관계없이 예측 모델을 돌리는 시점, default: 시스템 날짜)
                        (예측 모델을 돌리는 시점에 따라 데이터가 같은 예측 시점의 예측 결과라도 다른 경로에 저장됨)
        Returns:
            pandas.DataFrame
    '''

    mdl_nm = 'INF'
    # pred_date에 해당하는 버전의 모델 명
    set_ver_q = get_set_ver_q(pred_date)

    path_pred_rslt = f'{path_CRACK_MODEL}/{set_ver_q}/PRED/{pred_date}/{today}/'

    if not os.path.exists(f'{path_pred_rslt}model_input/'):
        os.makedirs(f'{path_pred_rslt}model_input/', exist_ok=True)
           

    # DataFrame for Daily Prediction Result (해당 예측시점에서 예측된 Target 10-70 결과)
    # 예측 타겟 길이에 따른 각각의 데이터와 모델로 예측하고 예측결과 concatenation
    inf_daily_rslt = pd.DataFrame(columns = ['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD',
                                                       'TARGET_DATE', 'TARGET_HALF_M', 'PRED_VAL', 'CRACK_VAL', 'PRED_TARGET_POINT', 'UPDATE_DATE'])
    for sl in range(10, 80, 10):    
        # 예측 시퀀스에 따른 모델이 저장된 경로 
        path_saved_mdl = f'{path_CRACK_MODEL}/{set_ver_q}/{mdl_nm}/ITER/checkpoints/'

        # 모델에 인풋으로 넣어 줄 Parameter 설정
        args = inf_args(set_ver_q, pred_date, sl)
        # 예측 시점과 예측 시퀀스에 맞는 경로를 parameter에 추가
        args.checkpoints = path_saved_mdl # location of model checkpoints
        args.root_path = f'{path_pred_rslt}model_input/' # root path of data file

        # 모델에 인풋으로 넣어 줄 데이터 생성하고 모델이 사용할 수 있도록 알맞는 경로에 저장
        # 모델 실행시 모델이 직접적으로 경로에 접근하여 데이터 사용 (현재 스크립트에서 따로 모델에 데이터 넣어주지 X)
        input_data = create_input_data(pred_date, path_CRACK_VAR, mdl_nm, sl)
        input_data.to_csv(args.root_path+args.data_path, index=False)
        
        buffer = io.StringIO()
        input_data.info(buf=buffer)
        input_data_info = buffer.getvalue()
        with open(args.root_path+f"{mdl_nm}_top30_ratio_model_input_info_{set_ver_q}_{pred_date}_{sl}.txt", "w",
                  encoding="utf-8") as f:  
            f.write(input_data_info) 


        # 모델 setting값 설정하고 setting값 맞는 경로 설정/생성
        # ex) informer_nh8_sl180_ll10_bs20_dr0.05_itr1_v2022-12-31_10 
        #     ---> 주요 파라미터 값으로 설정된 setting값(str) 으로 모델 checkpoint가 저장되어 있음
        setting = f'{args.model}_nh{args.n_heads}_sl{args.seq_len}_ll{args.label_len}_bs{args.batch_size}_dr{args.dropout}_itr{1}_{set_ver_q}_{sl}'
        #path_join =  f'{mdl_path}/checkpoints/{setting}'

        # 위에서 설정된 parameter와 setting값에 따라 모델 불러와서 예측 ---> DataFrame으로 정리
        Exp = Exp_Informer
        exp = Exp(args)

        tmp_rslt = pd.DataFrame({'TARGET_DATE': pd.bdate_range(start=pred_date, periods=sl+1).astype(str).tolist()[1:], # 예측일 이후 sl일
                                        'PRED_VAL': exp.predict_daily(setting, True)[0][0,:,-1]}) # 모델 예측 결과
        tmp_rslt['TARGET_HALF_M'] = tmp_rslt.TARGET_DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
        tmp_rslt['PRED_DATE'] = pred_date
        tmp_rslt['MDL_NM'] = mdl_nm
        tmp_rslt['SET_VER'] = set_ver_q
        tmp_rslt['TYPE_NM'] = 'top300_ratio'
        tmp_rslt['MDL_ID'] = tmp_rslt.SET_VER + tmp_rslt.TYPE_NM
        tmp_rslt['PRED_TARGET_POINT'] =  f'T{sl}'
        tmp_rslt['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

        # Crack 변화율 예측값 -> 변화율 기반 예측값 (절대값) 변환 위한 sl일 이전 실제 crack 값 들고오기
        tmp_real_crack = pd.DataFrame(pd.bdate_range(end=pred_date, periods=sl).strftime('%Y-%m-%d'), columns=['DATE'])
        tmp_real_crack = pd.merge(tmp_real_crack, dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']],
                                 on='DATE', how='left').fillna(method='ffill')
       
        tmp_rslt['CRACK_VAL'] =  (1+tmp_rslt.PRED_VAL)*tmp_real_crack.CRACK_VAL 

        # 예측 일자 기준 TARGET_HALF_M INDEX (TARGET_HALF_M가 예측일자가 속한 반월보다 INDEX 반월 뒤)
        tmp_rslt['TARGET_PERIOD'] = target_period_list(pred_date, tmp_rslt.TARGET_HALF_M.tolist())

        # T10~70 모델 각각의 결과를 하나의 DataFrame에 concat
        inf_daily_rslt = pd.concat((inf_daily_rslt, tmp_rslt))

    # INF 일별예측결과 csv 저장
    inf_daily_rslt.reset_index(drop=True).to_csv(f'{path_pred_rslt}/{mdl_nm}_predict_result_{pred_date}_at_{today}.csv')
    return inf_daily_rslt



def dar_crack_daily_pred(pred_date, path_CRACK_VAR, path_CRACK_MODEL, 
                             today=datetime.today().strftime('%Y-%m-%d')):
    '''
    DeepAR 모델 일별 예측 결과 생성 - T10~70 모델의 결과 모두 포함
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
            path_CRACK_VAR(str): 전처리 이후 생성된 일별 데이터 저장 경로
                                 (dlp.dataset_paths['CRACK_VAR'], /datasets/DTS2022000213)
            path_CRACK_MODEL(str): 예측 시점에서 사용할 모델이 저장된 경로 (model checkpoint, setting 값 적재)
                                   (dlp.dataset_paths['CRACK_MODEL'], '/datasets/DTS2022000269')
            today(str): YYYY-mm-dd (예측 시점과 관계없이 예측 모델을 돌리는 시점, default: 시스템 날짜)
                        (예측 모델을 돌리는 시점에 따라 데이터가 같은 예측 시점의 예측 결과라도 다른 경로에 저장됨)
        Returns:
            pandas.DataFrame
    '''
    
    mdl_nm = 'DAR'
    # pred_date에 해당하는 버전의 모델 명
    set_ver_q = get_set_ver_q(pred_date)
    
    path_pred_rslt = f'{path_CRACK_MODEL}/{set_ver_q}/PRED/{pred_date}/{today}/'

    if not os.path.exists(f'{path_pred_rslt}model_input/'):
        os.makedirs(f'{path_pred_rslt}model_input/', exist_ok=True)

    dar_daily_rslt = pd.DataFrame(columns = ['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD',
                                                           'TARGET_DATE', 'TARGET_HALF_M', 'PRED_VAL', 'CRACK_VAL', 'PRED_TARGET_POINT', 'UPDATE_DATE'])


    for sl in range(10, 80, 10):
        path_saved_mdl = f'{path_CRACK_MODEL}/{set_ver_q}/{mdl_nm}/ITER/checkpoints/'

        iter_results = pd.read_csv(f'{path_CRACK_MODEL}/{set_ver_q}/{mdl_nm}/ITER/settings/{mdl_nm}_iter_results_{set_ver_q}_{sl}.csv') 

        # 모델에 인풋으로 넣어 줄 데이터 생성
        input_data = create_input_data(pred_date, path_CRACK_VAR, mdl_nm, sl)
        input_data.to_csv(f'{path_pred_rslt}model_input/{mdl_nm}_top30_model_input_{set_ver_q}_{pred_date}_{sl}.csv', index=False)

        buffer = io.StringIO()
        input_data.info(buf=buffer)
        input_data_info = buffer.getvalue()
        with open( f"{path_pred_rslt}model_input/{mdl_nm}_top30_model_input_info_{set_ver_q}_{pred_date}_{sl}.txt", "w",
                  encoding="utf-8") as f:  
            f.write(input_data_info)

        sl_tmp_rslt = pd.DataFrame()
        for setting in iter_results.setting:
            predictor = Predictor.deserialize(Path(path_saved_mdl+setting))
            test_data = ListDataset([{'start': input_data.date[0], 'target': input_data.CRACK}], freq='B')
            forecast_it, ts_it = make_evaluation_predictions(
                                                dataset=test_data,
                                                predictor=predictor,
                                                num_samples=2000)
            forecast_entry = next(forecast_it)

            tmp_rslt = pd.DataFrame(zip(pd.bdate_range(start=pred_date, periods=sl+1).strftime('%Y-%m-%d')[1:],
                np.median(forecast_entry.samples.T, axis=1)), columns=['TARGET_DATE', 'PRED_VAL'])

            sl_tmp_rslt = pd.concat((sl_tmp_rslt, tmp_rslt))

        sl_rslt = sl_tmp_rslt.groupby('TARGET_DATE').mean().reset_index()
        sl_rslt['TARGET_HALF_M'] = sl_rslt.TARGET_DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
        sl_rslt['PRED_DATE'] = pred_date
        sl_rslt['MDL_NM'] = mdl_nm
        sl_rslt['SET_VER'] = set_ver_q
        sl_rslt['TYPE_NM'] = 'top300'
        sl_rslt['MDL_ID'] = sl_rslt.SET_VER + sl_rslt.TYPE_NM
        sl_rslt['PRED_TARGET_POINT'] =  f'T{sl}'
        sl_rslt['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

        # Crack 변화율 예측값 -> 변화율 기반 예측값 (절대값) 변환 위한 sl일 이전 실제 crack 값 들고오기
        tmp_real_crack = pd.DataFrame(pd.bdate_range(end=pred_date, periods=sl).strftime('%Y-%m-%d'), columns=['DATE'])
        tmp_real_crack = pd.merge(tmp_real_crack, dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']],
                                 on='DATE', how='left').fillna(method='ffill')
        
        sl_rslt['CRACK_VAL'] =  (1+sl_rslt.PRED_VAL)*tmp_real_crack.CRACK_VAL 

        # 예측 일자 기준 TARGET_HALF_M INDEX (TARGET_HALF_M가 예측일자가 속한 반월보다 INDEX 반월 뒤)
        sl_rslt['TARGET_PERIOD'] = target_period_list(pred_date, sl_rslt.TARGET_HALF_M.tolist())

        # T10~70 모델 각각의 결과를 하나의 DataFrame에 concat
        dar_daily_rslt = pd.concat((dar_daily_rslt, sl_rslt))
        
    # DAR 일별예측결과 csv 저장
    dar_daily_rslt.reset_index(drop=True).to_csv(f'{path_pred_rslt}/{mdl_nm}_predict_result_{pred_date}_at_{today}.csv')
        
    return dar_daily_rslt



##########################################################################################################################################
###                                                              실행코드                                                               ###
##########################################################################################################################################

# 경로설정
print('checkpoint - 경로설정 start')
path_CRACK_VAR = dlp.dataset_paths['CRACK_VAR']+'/data'
path_CRACK_MODEL = dlp.dataset_paths['CRACK_MODEL']+'/data'
print('checkpoint - 경로설정')


# 일별 예측 진행해야하는 예측시점 리스트를 생성하고, 예측 시점 별 일별 예측값 DB 적재
print('checkpoint - INF start')
pred_date_list = crack_daily_pred_date_list('INF')
print('checkpoint - INF')

if len(pred_date_list)>0:
    for pred_date in pred_date_list:
        inf_daily_rslt = inf_crack_daily_pred(pred_date, path_CRACK_VAR, path_CRACK_MODEL, today=datetime.today().strftime('%Y-%m-%d'))
        dbh.insert_into_crack_pred_daily(inf_daily_rslt)
else:
    print('ALL INFORMER DAILY PREDICTION RESULTS HAVE BEEN SATISFIED')
print('checkpoint - INF dbh.insert')
    
    
print('checkpoint - DAR start')
pred_date_list = crack_daily_pred_date_list('DAR')
print('checkpoint - DAR')

if len(pred_date_list)>0:
    for pred_date in pred_date_list:
        dar_daily_rslt = dar_crack_daily_pred(pred_date, path_CRACK_VAR, path_CRACK_MODEL, today=datetime.today().strftime('%Y-%m-%d'))
        dbh.insert_into_crack_pred_daily(dar_daily_rslt)
else:
    print('ALL DEEPAR DAILY PREDICTION RESULTS HAVE BEEN SATISFIED')
print('checkpoint - DAR dbh.insert')
