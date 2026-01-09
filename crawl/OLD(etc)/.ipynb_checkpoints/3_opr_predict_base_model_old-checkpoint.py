# -*- coding: utf-8 -*-
""
'''
 Install Packages 
'''
import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('gluonts==0.11.4') # DeepAR Model Package


################################################################################################################################################################
#                                                                INFORMER DAILY PREDICTION
# ###############################################################################################################################################################


""
'''
 Packages 
'''

# 기본 Packages
import pandas as pd
from pandas.tseries.offsets import BDay, DateOffset
import numpy as np
from datetime import datetime
from datetime import date
from tqdm import tqdm

# System path 지정
import sys
import os
import dlp
import glob
import shutil

# ML/DL 내 DB path 지정 
path_CRACK_MODEL = dlp.dataset_paths['CRACK_MODEL'] # CRACK_MODEL - model checkpoint, setting 값 적재 DB
path_target = dlp.dataset_paths['BULKDATA']+'/data/' # 가격예측_원장 - target 값 적재 DB
path_bmdl = dlp.dataset_paths['BMDL']+'/data/' #datasets :납사_BaseModel
# path_com = dlp.dataset_paths['COMMON']+'/data/' #datasets :납사_ModelCom

# sys.path.append(path_com)
sys.path.append(path_bmdl)

# 모델 관련 Packages
import torch
from eyutils.metrics import metric # 모델 정확도 계산 
from eyutils.tools import dotdict # 모델 args dictionary 지정 
from exp1.exp_informer import Exp_Informer # Informer 
import mxnet as mx 
from DeepAR import deepar_util as d_util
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
from gluonts.model.predictor import Predictor
from pathlib import Path


# DB 함수
from crack_packages import DBHelper
from crack_packages import DBOpenCrack
dbh = DBOpenCrack.DBOpenCrack(True, 'RECENT')


""
'''
 Function 
'''

# 예측일에 대한 set-ver 지정 (해당 예측일이 포함되는 분기의 마지막 날, e.g. 예측일: 2022-12-25 → 2022-12-31)
def get_set_ver(today):
    year = str(today).split('-')[0]
    month = int(str(today).split('-')[1])
    
    if 1 <= month <= 3:
        return year + '-03-31'
    elif 4 <= month <= 6:
        return year + '-06-30'
    elif 7 <= month <= 9:
        return year + '-09-30'
    elif 10<= month <= 12:
        return year + '-12-31'

# Today's Date
from datetime import date
today = date.today().strftime('%Y-%m-%d')
    
# 예측일자 기준 전 20일 예측 빈 날짜 리스트
def check_base_pred_empty(mdl_nm, pred_str_date=today): # hardcoded params
    
    check_str_date = datetime.strftime((datetime.strptime(pred_str_date,'%Y-%m-%d')-BDay(20)),'%Y-%m-%d') # 예측일 기준 20일 전 날짜
    pred_end_date_t = datetime.strftime((datetime.strptime(pred_str_date,'%Y-%m-%d')),'%Y%m%d') # 20일 구간의 마지막 날짜
    check_str_date_t = datetime.strftime((datetime.strptime(check_str_date,'%Y-%m-%d')),'%Y%m%d') # 20일 구간의 첫 날짜
    check_date_range = pd.date_range(check_str_date_t, pred_end_date_t, freq='B') # 20일 구간 Bday
    check_date_range = [datetime.strftime(x,'%Y-%m-%d') for x in check_date_range] # 형식 변경 
    
    base_pred_rslt = dbh.select_from_crack_pred_daily() # DB 내 예측값 Import 
    base_pred_rslt = base_pred_rslt[(base_pred_rslt['PRED_DATE'] >= check_str_date)&
                                  (base_pred_rslt['PRED_DATE'] < pred_str_date)&
                                  (base_pred_rslt['MDL_NM'].str.contains(mdl_nm))]
    base_pred_rslt=base_pred_rslt.sort_values(by=['PRED_DATE','TARGET_DATE']) # 예측 구간 & 모델 INF 예측값을 PRED_DATE, TARGET_DATE로 정렬  
    
    pred_dt = list(base_pred_rslt['PRED_DATE'].drop_duplicates()) # PRED_DATE 나열
    empty_dt = list(set(check_date_range) - set(pred_dt)) # 체크할 20일에서 DB에 적재된 날짜 제외
    empty_dt.sort() # 빈 날짜 list-up
    
    return empty_dt

# /// 
def sample_dataframe(forecast):
    samples = forecast.samples
    ns, h = samples.shape
    dates = pd.date_range(forecast.start_date.to_timestamp(), freq=forecast.freq, periods=h)
    return pd.DataFrame(samples.T, index=dates)
    
""
'''
 예측일 날짜 기반 예측일 리스트 생성 
'''



# Target 업데이트 날짜 리스트
saved_target = dbh.select_from_target_crack() # DB에 저장되어 있는 크랙값(target) 호출

latest_file = sorted(glob.glob(f'{path_target}/CRACK/*/UPDATE/UPDATE_RPA_SHIP_D_*'))[-1] # 가격예측_원장에서 INT_DAILY 파일이 업데이트된 마지막 날짜 (여러개 파일 들여다보는 거로 수정해야 할 수도)
to_update_date = [] # 업데이트 날짜
to_insert_date = [] # 업데이트 날짜 이전에 업데이트 된 날짜들 (e.g. 1월 20일에 18, 19일까지 업데이트 됐을 경우 18, 19일이 이에 해당)
if latest_file.split('/')[5][1:] == today:
    data = pd.read_csv(latest_file).sort_values(by='Date')
    latest_date_list = data.Date # 업데이트된 데이터의 날짜를 저장하여 (현재는 전체 날짜를 모두 저장, 일부분만 살펴보고 싶으면 인덱싱해야함)
    to_update_date = saved_target.DATE[saved_target.DATE.isin(latest_date_list)].to_list() # target DB 상 P-Key (DATE)와 비교하여 중복되는 날짜를 update 대상으로 지정
    to_insert_date = list(set(latest_date_list)-set(saved_target.DATE)) # DB에 없는 날짜의 경우, 신규 추가 record로 간주
    


pred_date_list = check_base_pred_empty('INF', today)
pred_date_list = sorted(pred_date_list + to_update_date + to_insert_date) # 예측값 빈 날짜 + 타겟 업데이트 날짜 + 추가 타겟 업데이트 날짜 


""
'''
 Model Predict 
'''

# Model Setting
mdl_version = 'top300_ratio' # Informer의 경우, 변수 top 300 중 EIA/INV 등 모든 데이터 분류에서 골고루 뽑힐 수 있게 비율을 조정해서 변수를 선택함 
sl_list = [10, 20, 30, 40, 50, 60, 70] # Target 10 ~ 70 

# Predict Start
for date in pred_date_list: # 예측 일자 리스트 만큼 예측 실시 
    
    try: # 예측 일에 데이터가 없는 경우는 예측을 하지 못하여 pass 처리 → 다음날 20일 구간 안에서는 계속 예측 실시 
        
        print(f'################## / {date} / INF PREDICT START ######################')
         
        # 예측 결과 저장을 위한 df 생성
        all_combine = pd.DataFrame(columns = ['SET_VER_Q', 'TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_VAL'])
        
        for sl in sl_list:

            # set_ver_q 지정
            set_ver = get_set_ver(date) # 예측일 set_ver 지정 
            set_ver_q = 'v' + set_ver 
            

            ############################################################# 1. Setting #############################################################
            ''' 
            모델 예측 전 필요 변수/경로 셋팅 
            
            - Seed 및 Model Args에 필요한 변수 셋팅
            - 예측 결과 / 데이터 / 모델 저장 경로 셋팅 
            '''
            
            # Seed 고정 
            seed = 2022
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            np.random.seed(seed)

            # 중간 결과 df 생성 - Target 10 ~ 70 예측 후 Combine 
            res_comb = pd.DataFrame(columns = ['SET_VER_Q', 'TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_VAL'])
            
            idx = sl/10 # idx로 단기와 장기의 input 데이터 조정 
            len_ = sl # pred_len 
            target_shift = 'T'+str(sl)

            # 예측 결과 저장 경로 
            path_res = f'{path_CRACK_MODEL}/PREDICT/INF/{set_ver_q}/{today}/{date}/'  
            
            if not os.path.exists(f'{path_res}/'): 
                os.makedirs(f'{path_res}/', exist_ok = True)
            if not os.path.exists(f'{path_res}/model_input/'):
                os.makedirs(f'{path_res}/model_input/', exist_ok = True)

            # 데이터 저장 경로 
            data_path = '/datasets/DTS2022000213/data/v' + date + '/TRAIN_TEST_SET/'

            # 모델 저장 경로 
            mdl_path = f'{path_CRACK_MODEL}/MODEL/INF/ITER/CHECK_POINTS/{set_ver_q}/SHIFT_{sl}/'

            
            ############################################################# 2. Data Import #############################################################
            '''
            모델 Input Data 생성 
            
            - X Test Set, Crack 변화율
            - Crack(Target) 값이 제대로 없데이트되지 않을 시 fowardfill로 대체 
            '''
            
            # 모델 데이터 생성 
            all_versions_base = [f.split("/")[-1] for f in glob.glob(data_path+"*")] # 데이터 경로 내 데이터 리스트
            all_versions_rate = [x for x in all_versions_base if "float" not in x and "diff" not in x] # 데이터 리스트 내 rate 포함 데이터
            all_versions = all_versions_rate
            all_versions.sort()

            x_test_sets = [x for x in all_versions if "X" in x] # 데이터 내 X Test Set
            x_test_sets.sort()
            
            x_test_use = [nm for nm in x_test_sets if 'X_'+ mdl_version in nm if nm.split('_')[-1].replace('.csv','') == str(sl)][0] # Target(10~70)에 맞는 데이터 셋 
            x_test = pd.read_csv(data_path + x_test_use)
            
            x = x_test
            x = x.iloc[:, :31] # 변수 30개만 사용 
            set_ts = x.copy()
            x_date_list = x.Date.tolist() # crack 업데이트 여부 확인을 위한 x data의 datelist 생성 

            # Crack 변화율  
            crack = dbh.select_from_target_crack() # Crack 데이터            
            crack = crack.query('DATE in @x_date_list')[['DATE', 'CRACK_CHGRAT' + str(sl)]] # Crack 변화율 (Target 10 ~ 70)

            # Crack(Target) 업데이트가 안되었을 시 보정 
            if (x.shape[0]-crack.shape[0]) == 0: 
                y = crack
            else:
                y = crack.append(crack.iloc[-(x.shape[0]-crack.shape[0]):, :]) 
            y.DATE = x.Date.values 
            y.columns = ['Date', f'CRACK_{sl}']
            res_y = y.copy()
            
            # Input Data Columns
            col = []
            col.extend(set_ts.columns[:31]) # X test columns
            col.append(res_y.columns[-1]) # Crack 변화율 columns
            
            # X, Crack 변화율 Merge 후 사용 Columns로 인덱싱 
            set_ts.reset_index(inplace=True, drop=True) # X test Data
            input_res = res_y.merge(set_ts, on = 'Date') # Crack 변화율과 Merge
            input_res = input_res[col] # 사용 Columns로 인덱싱 
            input_res.rename(columns={'Date':'date'},inplace=True)

            print('    MDL_VERSION : ', mdl_version, 'SHIFT : ', sl)
            print('    X DATA : ', x_test_use)
            
            
            ############################################################# 3. Model Parameter #############################################################
            '''
            Informer Parameter 셋팅
            
            - Informer의 경우 고정 parameter로 iter 1번 실행
            - 주요 Parameter: n_heads, seq_len, label_len, batch_size, dropout
            '''
            
            # 모델 Parameter 설정 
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

            test_data = 'fcst_'+str(sl)+'_top30_chgrat_ts_test.csv'
            pred_period = len_
            args.pred_len = len_
            args.data_path = test_data
            args.freq = 'd'
            args.checkpoints = f'{mdl_path}/checkpoints/' # location of model checkpoints
            args.root_path = f'{path_res}/model_input/' # root path of data file

            
            ############################################################# 4. Model Implement #############################################################
            '''
            모델 Import 및 예측
             
            - 예측 분기, Target 10 ~ 70마다 CRACK_MODEL/MODEL/INF/ITER/CHECK_POINTS/에 저장된 모델 Import
            (e.g. CRACK_MODEL/MODEL/INF/ITER/CHECK_POINTS/v2022-12-31/SHIFT_10/checkpoints/informer_nh8_sl180_ll10_bs20_dr0.05_itr1_v2022-12-31_10)
            '''
            
            # 모델 Setting
            setting = '{}_nh{}_sl{}_ll{}_bs{}_dr{}_itr{}_{}_{}'.format(
                args.model, args.n_heads, args.seq_len, args.label_len, args.batch_size, args.dropout, 
                1, set_ver_q, sl) 
            
            Exp = Exp_Informer
            exp = Exp(args)

            # 저장 모델 Import 
            path_join =  f'{mdl_path}checkpoints/{setting}'
            for folder in [path_join]:
                try:
                    os.mkdir(folder)
                except FileExistsError as e:
                    print(e)

            # Input Data 예측일 이전으로 인덱싱 
            input_ts = input_res.copy()
            input_ts.sort_values(by=['date'], inplace=True, ignore_index=True)
            input_ts = input_ts[input_ts.date < date]
            
            # Target에 따라 Input Data 조정 
            ts = input_ts.iloc[-1500:, :] if idx >= 3 else input_ts.iloc[-args.seq_len-args.pred_len-args.pred_len:, :] # Target이 10~30일 경우 최신 데이터만, 40~70은 -1500까지 Input데이터로 사용 
            ts.to_csv(args.root_path+test_data, index=False)
            

            # Predict
            pred_ = exp.predict_daily(setting, True)[0]
            date_ = (pd.to_datetime(ts[-len_:]['date'])+BDay(len_)).astype(str).reset_index(drop = True) # PRED_DATE
            pred_res = pd.DataFrame(pred_[0,:,-1], columns = ['PRED_VAL']) # PRED_VALUE
            pred_res['PRED_DATE'] = date 
            pred_res['PRED_TARGET_DATE'] = date_
            pred_res['PRED_TARGET_POINT'] = target_shift
            pred_res['VERSIONS'] = mdl_version 
            pred_res['TARGET'] = 'RATE'
            pred_res['SET_VER_Q'] = set_ver_q

            res_comb = pd.concat([res_comb, pred_res])
            all_combine = pd.concat([all_combine, pred_res])

            print("    Result Shape : ", np.shape(res_comb))
            print("    ======================================================================")

            torch.cuda.empty_cache()

        print(f'################## {date} / {mdl_version} DONE ######################')
        
        
        ############################################################# 5. Predict Value Conversion #############################################################
        '''
        예측값(변화율) → 변화율 기반 예측값으로 변환 
    
        - Target Point 기준 Date Diff 생성 (e.g. T70 → Date Diff = 70)
        - Target Date - Date Diff한 Date 기준 Target 값 Merge
        - Merge된 Target * 예측 변화율로 최종 예측값 산출 
        '''

        all_combine_cp = all_combine.copy()
        
        # Target, Pred Date 반월물 표기 
        all_combine_cp['TARGET_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in all_combine_cp.PRED_TARGET_DATE]
        all_combine_cp['PRED_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in all_combine_cp.PRED_DATE]

        # 분기 별 순서 리스트업 
        dd_df = []
        for yyyy_mm in [d[:-3] for d in pd.date_range(start='2020-01-01', end='2200-12-31', freq='M').strftime('%Y-%m-%d')]:
            for mm in ['_1H', '_2H']:
                result = yyyy_mm + mm
                dd_df.append(result)
                del mm, result
            del yyyy_mm

        dd_df = pd.DataFrame({'dd': dd_df})
        dd_df['df'] = dd_df.index + 1

        # Target Point 기준 Diff Date 생성
        all_combine_cp['DATE_DIF'] = all_combine_cp['PRED_TARGET_POINT'].apply(lambda x: int(x[1:]))
        all_combine_cp['DATE_DIF'] = all_combine_cp['DATE_DIF'].astype(int)

        # Crack Data
        crack = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']]
        crack.columns = ['DATE', 'Crack']
        crack.DATE = pd.to_datetime(crack.DATE)

        # Target이 업데이트가 안되었을 시 보정 
        crack_df = pd.DataFrame()  
        crack_df['DATE'] = pd.bdate_range(start='2015-01-01', end=today, freq='B').strftime('%Y-%m-%d').to_list() # 예측일까지의 date 생성
        crack_df.DATE = pd.to_datetime(crack_df.DATE)

        crack = pd.merge(crack_df, crack, how='left')
        crack = crack.fillna(method='ffill')
        df_crack = crack.copy()
        df_crack.columns = ['PRED_TARGET_DATE', 'TRUE_CRACK']
        df_crack['PRED_TARGET_DATE'] = df_crack['PRED_TARGET_DATE'].astype(str)
        
        # Target Date - Date diff한 값(예측 변화율 곱하기 이전 Date)기준 Crack 값 Merge 
        all_combine_cp['RATE_OG_DT'] = pd.to_datetime(all_combine_cp['PRED_TARGET_DATE']) - all_combine_cp['DATE_DIF'].apply(lambda x: BDay(int(x)))
        all_combine_cp['RATE_OG_DT'] = all_combine_cp['RATE_OG_DT'].astype(str) # Rate_Original_Date
        all_combine_cp = pd.merge(all_combine_cp, df_crack.rename(columns={'PRED_TARGET_DATE': 'RATE_OG_DT', 'TRUE_CRACK': 'RATE_OG_CRACK_VAL'}), on=['RATE_OG_DT'], how='left') # date_dff 한 값 기준으로 Crack 값 merge
        all_combine_cp = pd.merge(all_combine_cp, df_crack, on=['PRED_TARGET_DATE'], how='left') # target date 기준으로 crack 값 merge
        all_combine_cp = pd.merge(all_combine_cp, dd_df.rename(columns={'dd': 'PRED_HALF_MONTH', 'df': 'pred_half_num'}), on=['PRED_HALF_MONTH'], how='left')
        all_combine_cp = pd.merge(all_combine_cp, dd_df.rename(columns={'dd': 'TARGET_HALF_MONTH', 'df': 'target_half_num'}), on=['TARGET_HALF_MONTH'], how='left')
        all_combine_cp['use_yn'] = all_combine_cp.target_half_num - all_combine_cp.pred_half_num # use_yn을 구하기 위한 분기별 순서 차 생성

        ## PRED_VAL_CONVERT
        lst_ind = all_combine_cp[all_combine_cp.DATE_DIF > 0].index # date diff가 0인 것들 제외 
        all_combine_cp['PRED_VAL_CONVERT'] = all_combine_cp['PRED_VAL'].copy()
        all_combine_cp.loc[lst_ind, 'PRED_VAL_CONVERT'] = (1 + all_combine_cp.PRED_VAL) * all_combine_cp.RATE_OG_CRACK_VAL # 예측값 변환 
        all_combine_cp.PRED_VAL_CONVERT = all_combine_cp.PRED_VAL_CONVERT.astype('float') 
        all_combine_cp.PRED_VAL = all_combine_cp.PRED_VAL.astype('float')
        all_combine_cp = all_combine_cp.groupby(['SET_VER_Q', 'TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_HALF_MONTH', 'TARGET_HALF_MONTH', 'use_yn']).mean()[['PRED_VAL', 'PRED_VAL_CONVERT']].reset_index()

        # DB 형식에 맞게 값 변환 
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
        
        print(all_combine_cp)
        
        # 예측 결과값 저장 
        predict_data = f'informer_predict_results_{date}.csv'
        all_combine_cp.to_csv(path_res + predict_data, index=False)

        
        # 예측 결과값 적재 
        dbh.insert_into_crack_pred_daily(all_combine_cp)

    except:
        
        # 해당 예측일에 대한 model input이 제대로 안 생성되었을 시 해당 폴더 삭제             
        if len(glob.glob(f'{path_CRACK_MODEL}/PREDICT/INF/{set_ver_q}/*/{date}/*/*')) == 0:
            shutil.rmtree(f'{path_CRACK_MODEL}/PREDICT/INF/{set_ver_q}/{today}/{date}')
            
        print(f"Data on {date} doesn't prepared, so check on it.")

        
        
        

################################################################################################################################################################
#                                                                DEEPAR DAILY PREDICTION
# ###############################################################################################################################################################






""
'''
 Function 
'''




""
'''
 예측일 날짜 기반 예측일 리스트 생성 
'''

# # Today's Date
# today = date.today().strftime('%Y-%m-%d')

# Target 업데이트 날짜 리스트	
saved_target = dbh.select_from_target_crack() # DB에 저장되어 있는 크랙값(target) 호출	
latest_file = sorted(glob.glob(f'{path_target}/CRACK/*/UPDATE/UPDATE_RPA_SHIP_D_*'))[-1] # 가격예측_원장에서 INT_DAILY 파일이 업데이트된 마지막 날짜 (여러개 파일 들여다보는 거로 수정해야 할 수도)	
to_update_date = [] # 업데이트 날짜	
to_insert_date = [] # 업데이트 날짜 이전에 업데이트 된 날짜들 (e.g. 1월 20일에 18, 19일까지 업데이트 됐을 경우 18, 19일이 이에 해당)	
if latest_file.split('/')[5][1:] == today:	
    data = pd.read_csv(latest_file).sort_values(by='Date')	
    latest_date_list = data.Date # 업데이트된 데이터의 날짜를 저장하여 (현재는 전체 날짜를 모두 저장, 일부분만 살펴보고 싶으면 인덱싱해야함)	
    to_update_date = saved_target.DATE[saved_target.DATE.isin(latest_date_list)].to_list() # target DB 상 P-Key (DATE)와 비교하여 중복되는 날짜를 update 대상으로 지정	
    to_insert_date = list(set(latest_date_list)-set(saved_target.DATE)) # DB에 없는 날짜의 경우, 신규 추가 record로 간주	
    	
	
pred_date_list = check_base_pred_empty('DAR', today)	
pred_date_list = sorted(pred_date_list + to_update_date + to_insert_date) # 예측값 빈 날짜 + 타겟 업데이트 날짜 + 추가 타겟 업데이트 날짜 


""
'''
 Model Predict 
'''

# Model Setting
mdl_version = 'top300_top30' # DeepAR의 경우, 변수 top 300 중 비율 고려없이 top 30 변수를 선택함 
sl_list = [10, 20, 30, 40, 50, 60, 70]


for date in pred_date_list: # 예측 일자 리스트 만큼 예측 실시 
    
    try:  # 예측 일에 데이터가 없는 경우는 예측을 하지 못하여 pass 처리 → 다음날 20일 구간 안에서는 계속 예측 실시 	
        	
        print(f'################## / {date} / DAR PREDICT START ######################')
        
        # 예측 결과 저장을 위한 df 생성	
        all_combine = pd.DataFrame(columns = ['TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_VAL'])
        
        # date에 대한 set_ver_q 지정 
        set_ver= get_set_ver(date)
        set_ver_q = 'v' + set_ver

        for sl in sl_list:
            
            
            ############################################################# 1. Setting #############################################################	
            ''' 	
            모델 예측 전 필요 변수/경로 셋팅 	
            	
            - Seed 및 Model Args에 필요한 변수 셋팅	
            - 예측 결과 / 데이터 / 모델 저장 경로 셋팅 	
            '''
            
            # Iter Results
            iter_results = pd.read_csv(f'{path_CRACK_MODEL}/MODEL/DAR/ITER/SETTINGS/iter_results_' + set_ver_q + '_' + str(sl) + '.csv') 
            settings = iter_results.sort_values(by='mse').setting # mse가 작은 순서대로 모델 setting값

            for setting in settings:
                print(f'Test Model : {setting}')
                
                # 중간 결과 df 생성 - Target 10 ~ 70 예측 후 Combine 
                res_comb = pd.DataFrame(columns = ['TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_VAL'])
                
                idx = sl/10 # idx로 단기와 장기의 input 데이터 조정 	
                len_ = sl # pred_len 
                target_shift = 'T'+str(sl)

                ## 결과 저장 경로 
                path_res = f'{path_CRACK_MODEL}/PREDICT/DAR/{set_ver_q}/{today}/{date}/'  
                
                if not os.path.exists(path_res):
                    os.makedirs(path_res, exist_ok = True)
                if not os.path.exists(f'{path_res}/model_input/'):
                    os.makedirs(f'{path_res}/model_input/', exist_ok = True)
                
                ## 모델 저장 경로 
                mdl_path = f'{path_CRACK_MODEL}/MODEL/DAR/ITER/CHECK_POINTS/{set_ver_q}/SHIFT_{sl}' 

                ## 데이터 저장 경로 
                data_path = '/datasets/DTS2022000213/data/v' + date + '/TRAIN_TEST_SET/'
            
                 	
                ############################################################# 2. Data Import #############################################################	
                '''	
                모델 Input Data 생성 	

                - X Test Set, Crack 변화율	
                - Crack(Target) 값이 제대로 없데이트되지 않을 시 fowardfill로 대체 	
                '''	

                # 모델 데이터 생성 
                all_versions_base = [f.split("/")[-1] for f in glob.glob(data_path+"*")] # 데이터 경로 내 데이터 리스트	
                all_versions_rate = [x for x in all_versions_base if "float" not in x and "diff" not in x] # 데이터 리스트 내 rate 포함 데이터	
                all_versions = all_versions_rate	
                all_versions.sort()
                
                x_test_sets = [x for x in all_versions if "X" in x] # 데이터 내 X Test Set	
                x_test_sets.sort()	

                x_test_use = [nm for nm in x_test_sets if 'X_'+ mdl_version in nm if nm.split('_')[-1].replace('.csv','') == str(sl)][0] # Target(10~70)에 맞는 데이터 셋 	
                x_test = pd.read_csv(data_path + x_test_use)	

                x = x_test	
                x = x.iloc[:, :31] # 변수 30개만 사용 	
                set_ts = x.copy()	
                x_date_list = x.Date.tolist() # crack 업데이트 여부 확인을 위한 x data의 datelist 생성 
                
                # Crack 변화율  	
                crack = dbh.select_from_target_crack() # Crack 데이터            	
                crack = crack.query('DATE in @x_date_list')[['DATE', 'CRACK_CHGRAT' + str(sl)]] # Crack 변화율 (Target 10 ~ 70)
                
                # Crack(Target) 업데이트가 안되었을 시 보정 	
                if (x.shape[0]-crack.shape[0]) == 0: 	
                    y = crack	
                else:	
                    y = crack.append(crack.iloc[-(x.shape[0]-crack.shape[0]):, :]) 	
                y.DATE = x.Date.values 	
                y.columns = ['Date', f'CRACK']	
                res_y = y.copy()	

                # Input Data Columns	
                col = []	
                col.extend(set_ts.columns[:31])	# X Test columns
                col.append(res_y.columns[-1]) # Crack 변화율 columns	

                # X, Crack 변화율 Merge 후 사용 Columns로 인덱싱 	
                set_ts.reset_index(inplace=True, drop=True) # X test Data	
                input_res = res_y.merge(set_ts, on = 'Date') # Crack 변화율과 Merge	
                input_res = input_res[col] # 사용 Columns로 인덱싱 	
                input_res.rename(columns={'Date':'date'},inplace=True)

                print('MDL_VERSION : ', mdl_version, 'SHIFT : ', sl)
                print('X DATA : ', x_test_use)

                
                ############################################################# 3. Model Implement #############################################################	
                '''	
                모델 Import 및 예측	

                - DeepAR의 경우 GRID, ITER(2번)을 모두 실행한 모델에 기반하여 예측 
                - ITER에 대한 모델 Setting 구분은 iter 뒤 숫자로 표기 (e.g. deepar_nh8_sl180_ll10_bs20_dr0.05_itr1_v2022-12-31_10, deepar_nh8_sl180_ll10_bs20_dr0.05_itr2_v2022-12-31_10)
                - 예측 분기, Target 10 ~ 70마다 CRACK_MODEL/MODEL/DAR/ITER/CHECK_POINTS/에 저장된 모델 Import	
                (e.g. CRACK_MODEL/MODEL/DAR/ITER/CHECK_POINTS/v2022-12-31/SHIFT_10/checkpoints/deepar_nh8_sl180_ll10_bs20_dr0.05_itr1_v2022-12-31_10)	
                '''
                
                # 모델 Import 
                predictor = Predictor.deserialize(Path(mdl_path+'/checkpoints/'+setting))

                # Input Data 예측일 이전으로 인덱싱 
                input_ts = input_res.copy()
                input_ts.sort_values(by=['date'], inplace=True, ignore_index=True)
                input_ts = input_ts[input_ts.date < date] # 예측일 전까지 인덱싱 
                input_ts = input_ts.set_index("date", drop=False) # date로 인덱스 고정 

                pred_period = len_
                test_data = ListDataset(
                    [{"start": input_ts.index[0], "target": input_ts.CRACK[:], }],
                    freq = "B"
                )
                
                # test data 이용하여 예측 분포 생성 - DeepAR은 test data의 값을 이용해 예측값의 확률 분포를 구하여 예측값을 구함
                entry = next(iter(test_data)) # test_data 리스트화 제거 
                test_series = to_pandas(entry) # test_data df화

                forecast_it, ts_it = make_evaluation_predictions(
                    dataset=test_data,  # test dataset
                    predictor=predictor,  # predictor
                    num_samples=2000,  # 횟수만큼 샘플을 구하여 확률 분포를 구함
                ) 
                forecasts = list(forecast_it) # 함수 → 결과 리스트화 
                forecast_entry = forecasts[0] # 확률 분포 예측 결과  

                ## output
                forecast=pd.DataFrame(sample_dataframe(forecast_entry)) # 인덱스로 date로 확률 분포를 df화 
                
                daily_med = []
                median=np.median(forecast, axis = 1) # 확률분포의 중앙값으로 예측값을 취함          
                aa = pd.DataFrame(list(zip(forecast.index.tolist(), median)))
                for ii in range(len(aa)):
                    daily_med.append(aa.loc[ii, 1]) # pred value 

                date_ = (pd.to_datetime(input_ts[-len_:]['date'])+(BDay(len_))).astype(str).reset_index(drop = True) # target date
                ff2 = pd.DataFrame(daily_med, index = [date_]).reset_index() # pred value
                ff2.columns = ['PRED_TARGET_DATE', 'PRED_VAL']

                ff2['PRED_DATE'] = date
                ff2['PRED_TARGET_POINT'] = target_shift
                ff2['VERSIONS'] = 'top300'
                ff2['TARGET'] = 'RATE'
                ff2['SET_VER_Q'] = set_ver_q
                res_comb = pd.concat([res_comb, ff2])
                all_combine = pd.concat([all_combine, ff2])

        print("======================================================================")
            
            
        ############################################################# 4. Predict Value Conversion #############################################################
        '''
        예측값(변화율) → 변화율 기반 예측값으로 변환 
    
        - Target Point 기준 Date Diff 생성 (e.g. T70 → Date Diff = 70)
        - Target Date - Date Diff한 Date 기준 Target 값 Merge
        - Merge된 Target * 예측 변화율로 최종 예측값 산출 
        '''

        all_combine_cp = all_combine.copy()
        
        # Target, Pred Date 반월물 표기 
        all_combine_cp['TARGET_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in all_combine_cp.PRED_TARGET_DATE]
        all_combine_cp['PRED_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in all_combine_cp.PRED_DATE]

        # 분기 별 순서 리스트업 
        dd_df = []
        for yyyy_mm in [d[:-3] for d in pd.date_range(start='2020-01-01', end='2200-12-31', freq='M').strftime('%Y-%m-%d')]:
            for mm in ['_1H', '_2H']:
                result = yyyy_mm + mm
                dd_df.append(result)
                del mm, result
            del yyyy_mm

        dd_df = pd.DataFrame({'dd': dd_df})
        dd_df['df'] = dd_df.index + 1

        # Target Point 기준 Diff Date 생성
        all_combine_cp['DATE_DIF'] = all_combine_cp['PRED_TARGET_POINT'].apply(lambda x: int(x[1:]))
        all_combine_cp['DATE_DIF'] = all_combine_cp['DATE_DIF'].astype(int)

        # Crack Data
        crack = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']]
        crack.columns = ['DATE', 'Crack']
        crack.DATE = pd.to_datetime(crack.DATE)

        # Target이 업데이트가 안되었을 시 보정 
        crack_df = pd.DataFrame()  
        crack_df['DATE'] = pd.bdate_range(start='2015-01-01', end=today, freq='B').strftime('%Y-%m-%d').to_list() # 예측일까지의 date 생성
        crack_df.DATE = pd.to_datetime(crack_df.DATE)

        crack = pd.merge(crack_df, crack, how='left')
        crack = crack.fillna(method='ffill')
        df_crack = crack.copy()
        df_crack.columns = ['PRED_TARGET_DATE', 'TRUE_CRACK']
        df_crack['PRED_TARGET_DATE'] = df_crack['PRED_TARGET_DATE'].astype(str)
        
        # Target Date - Date diff한 값(예측 변화율 곱하기 이전 Date)기준 Crack 값 Merge 
        all_combine_cp['RATE_OG_DT'] = pd.to_datetime(all_combine_cp['PRED_TARGET_DATE']) - all_combine_cp['DATE_DIF'].apply(lambda x: BDay(int(x)))
        all_combine_cp['RATE_OG_DT'] = all_combine_cp['RATE_OG_DT'].astype(str) # Rate_Original_Date
        all_combine_cp = pd.merge(all_combine_cp, df_crack.rename(columns={'PRED_TARGET_DATE': 'RATE_OG_DT', 'TRUE_CRACK': 'RATE_OG_CRACK_VAL'}), on=['RATE_OG_DT'], how='left') # date_dff 한 값 기준으로 Crack 값 merge
        all_combine_cp = pd.merge(all_combine_cp, df_crack, on=['PRED_TARGET_DATE'], how='left') # target date 기준으로 crack 값 merge
        all_combine_cp = pd.merge(all_combine_cp, dd_df.rename(columns={'dd': 'PRED_HALF_MONTH', 'df': 'pred_half_num'}), on=['PRED_HALF_MONTH'], how='left')
        all_combine_cp = pd.merge(all_combine_cp, dd_df.rename(columns={'dd': 'TARGET_HALF_MONTH', 'df': 'target_half_num'}), on=['TARGET_HALF_MONTH'], how='left')
        all_combine_cp['use_yn'] = all_combine_cp.target_half_num - all_combine_cp.pred_half_num # use_yn을 구하기 위한 분기별 순서 차 생성

        ## PRED_VAL_CONVERT
        lst_ind = all_combine_cp[all_combine_cp.DATE_DIF > 0].index # date diff가 0인 것들 제외 
        all_combine_cp['PRED_VAL_CONVERT'] = all_combine_cp['PRED_VAL'].copy()
        all_combine_cp.loc[lst_ind, 'PRED_VAL_CONVERT'] = (1 + all_combine_cp.PRED_VAL) * all_combine_cp.RATE_OG_CRACK_VAL # 예측값 변환 
        all_combine_cp.PRED_VAL_CONVERT = all_combine_cp.PRED_VAL_CONVERT.astype('float') 
        all_combine_cp.PRED_VAL = all_combine_cp.PRED_VAL.astype('float')
        all_combine_cp = all_combine_cp.groupby(['SET_VER_Q', 'TARGET', 'VERSIONS', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_TARGET_POINT', 'PRED_HALF_MONTH', 'TARGET_HALF_MONTH', 'use_yn']).mean()[['PRED_VAL', 'PRED_VAL_CONVERT']].reset_index()

        # DB 형식에 맞게 값 변환 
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
        
        print(all_combine_cp)
        dbh.insert_into_crack_pred_daily(all_combine_cp)

        # 예측 결과값 저장 
        predict_data = f'deepar_predict_results_{date}.csv'
        all_combine_cp.to_csv(path_res + predict_data, index=False)

        
    except:
        
        # 해당 예측일에 대한 model input이 제대로 안 생성되었을 시 해당 폴더 삭제             
        if len(glob.glob(f'{path_CRACK_MODEL}/PREDICT/DAR/{set_ver_q}/*/{date}/*/*')) == 0:
            shutil.rmtree(f'{path_CRACK_MODEL}/PREDICT/DAR/{set_ver_q}/{today}/{date}')
            
        print(f"Data on {date} doesn't prepared, so check on it.")
        
