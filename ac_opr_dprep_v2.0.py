# -*- coding: utf-8 -*-

# (2023-01-30) v0.7
# df_log_lvi에 ChemVIX 변수 칼럼 추가 


import pandas as pd
from datetime import datetime
import ast
import dlp
import time
import re
import glob
import os
from pandas.tseries.offsets import BDay
import numpy as np
import math
import sys
from calendar import monthrange
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import multiprocessing
import argparse

# for bootstrap
## path 추가
import sys
sys.path.append('./src/common')
sys.path.append('./src/variable_management')
from var_management_formldl import ManageFSResults

import ac_preprocess_util as prep
import DBHelper_AC as dbh
import subprocess

def install(name):
    subprocess.call(['pip', 'install', name])

install('fbprophet')
install('prophet')
install('pygam')
install('convertdate')
install('statsmodels')
install('bayesian-optimization')
install('datatable')


today_real = datetime.today().strftime("%Y-%m-%d") #### 데이터 불러오는 기준
today = datetime.today().strftime("%Y-%m-%d") #### 저장기준


objective = 'Predict' #Predict : 변수제거 적용  / Retrain : 변수제거 미적용 Predict가 Default

try:
    objective = sys.argv[3] #실행 파라미터로 넘겨진 Objective가 있을 경우 덮어씌움
except:
    pass


if objective == 'Predict':
    ##### parameter 불러오기 ####################
    def params_init():

        global params 

        parser = argparse.ArgumentParser()

        parser.add_argument('--destination', type=int, default=100, metavar='N')

        if 'ipykernel' in sys.modules:
            args = parser.parse_args([])
        else:
            args = parser.parse_args()

        params = vars(args)


        # LOAD PARAMETERS FROM JOB_PARAMETERS & PIPELINE_PARAMETERS
        for eachkey in params:
            if eachkey in dlp.job_parameters.keys():
                try:
                    eachparam= int(dlp.job_parameters[eachkey])
                except:
                    try:
                        eachparam= float(dlp.job_parameters[eachkey])
                    except:
                        eachparam = dlp.job_parameters[eachkey]

                params[eachkey]=eachparam

            elif eachkey in dlp.pipeline_parameters.keys():
                try:
                    eachparam= int(dlp.pipeline_parameters[eachkey])
                except:
                    try: 
                        eachparam= float(dlp.pipeline_parameters[eachkey])
                    except:
                        eachparam = dlp.pipeline_parameters[eachkey]
                params[eachkey]=eachparam

            print('** PARAMS // %s: %s, dtype:%s'%(eachkey,params[eachkey],type(params[eachkey])))

    params_init()
    destination = params['destination']
    
else:
    today = sys.argv[1]
    destination = sys.argv[2]
    
dlp.logger.info(f'destination은 {destination}입니다.')


## 1: 운영, 0: 개발
if int(destination) == 1:
    dlp.logger.info('운영 배치입니다.')
    path_RAW = dlp.dataset_paths['RAW'] +'/data/'
    path_RAW_COMMON = path_RAW+'COMMON/'
    path_RAW_AC = path_RAW+'KOREX/'
    path_AMD = dlp.dataset_paths['AML'] +'/data/'
    path_PREP = dlp.dataset_paths['PREP'] +'/data/'
    path_LOG_opr = dlp.dataset_paths['LOG'] +'/opr/'
    
elif int(destination) == 0:    
    dlp.logger.info('개발 배치입니다.')
    path_RAW = dlp.dataset_paths['RAW'] +'/data/'
    path_RAW_COMMON = path_RAW+'COMMON/'
    path_RAW_AC = path_RAW+'KOREX/'
    path_AMD = dlp.dataset_paths['AML_D'] +'/data/'
    path_PREP = dlp.dataset_paths['PREP_D'] +'/data/'
    path_LOG_opr = dlp.dataset_paths['LOG_D'] +'/opr/'
    
else:
    dlp.logger.info('destination 설정 오류입니다.')
########################################


start = time.time()

path_LOG_today = path_LOG_opr+ today_real+'/'
path_LOG_opr_today = '{}{}/'.format(path_LOG_today,today)

path_PREP_prep = path_PREP+'prep/'
# 일별 전처리 완료 개별 파일 저장 경로
path_done = path_PREP_prep+'DONE'+today+'/'

## 전처리 여부 확인
## hardcoded
## 2024-04-09 update: lst에서 BULK_MV_D.csv 제거
lst = ['BULK_BOK_D.csv','BULK_BOK_M.csv','BULK_EIA_D.csv','BULK_FRED_D.csv','BULK_FRED_M.csv',
       'BULK_FRED_Q.csv','BULK_FRED_W.csv','BULK_GDELT_GKG_D.csv','BULK_INFO_D.csv',
       'BULK_INV_BONDS.csv','BULK_INV_CERTIFICATES.csv','BULK_INV_COMMODITIES.csv',
       'BULK_INV_CURRENCIES.csv','BULK_INV_ETFS.csv','BULK_INV_FUNDS.csv',
       'BULK_INV_FXFUTURES.csv','BULK_INV_INDICES.csv','BULK_INV_STOCKS.csv']


prep_flag = 1

for e in lst:
    if len(glob.glob(path_done + f"{e}")) == 0:
        prep_flag = -1
    break;

if ((len(glob.glob(path_done + f"df_imp_ti_v{today}.csv")) == 0)
    | (len(glob.glob(path_done + f"df_input_M+1_v{today}.csv")) == 0)
    | (len(glob.glob(path_done + f"df_input_M+4_v{today}.csv")) == 0)):
    prep_flag = -1

if objective=='Retrain':
    prep_flag = -1

## 전처리 파일이 없으면 실행해
if prep_flag == -1:

    if not os.path.exists(path_LOG_opr):
        os.mkdir(path_LOG_opr)

    if not os.path.exists(path_done):
        os.mkdir(path_done)

    if not os.path.exists(path_LOG_today):
        os.mkdir(path_LOG_today)

    if not os.path.exists(path_LOG_opr_today):
        os.mkdir(path_LOG_opr_today)

    df_log = pd.DataFrame([0],columns = ['status'])
    df_log['TODAY'] = today
    df_log.to_csv('{}prep_status.csv'.format(path_LOG_opr_today))


    '''
    ########################################
    1) 중요변수 버전 탐색
      - FS path에서 해당시점 최신 버전으로 조회
    ########################################
    '''
    
    path_FS = path_PREP+'fs/'
    select_date = prep.get_fs_ver(path_FS, today)
    path_fs = path_PREP+'fs/FS'+select_date+'/'

    df_log['FS_VER'] = select_date
    df_log.to_csv('{}prep_status.csv'.format(path_LOG_opr_today))

    target_db = 1
    var_meta = dbh.select_data('VAR_META', target_db)
    var_meta_chemvix = var_meta[var_meta.USED == 0]
    # ############## 날짜 sliding window로 변경?
    
    
    '''
    ########################################
    2) 기본 파라미터 및 날짜 설정
    ########################################
    '''
    ## hardcoded
    miss_min_date = (pd.to_datetime(today) - relativedelta(months=int(48))).strftime('%Y-%m-%d')
    end_date = (pd.to_datetime(today) - relativedelta(months=int(3))).strftime('%Y-%m')
    end_date = end_date+ '-' + str(monthrange(year=int(end_date.split('-')[0]), month=int(end_date.split('-')[1]))[1])
    train_end_date = (pd.to_datetime(end_date) - relativedelta(months=int(3))).strftime('%Y-%m')
    train_end_date = train_end_date+ '-' + str(monthrange(year=int(train_end_date.split('-')[0]), month=int(train_end_date.split('-')[1]))[1])
    prev_yrs = (pd.to_datetime(today) - relativedelta(months=int(30))).strftime('%Y-%m-01')
    prev_half_yr = (pd.to_datetime(today) - relativedelta(months=int(9))).strftime('%Y-%m-01')
    prev_half_yr = (pd.to_datetime(prev_half_yr) - timedelta(days=1)).strftime('%Y-%m-%d')
    ## hardcoded
    params = {
        'root_path' : path_PREP_prep,
        'run_date' : today,
        'var_meta' : var_meta,
        # 시계열 시작일
        'obs_start_date' : '2015-01-01',
        # 시계열 종료일
        'obs_end_date' : today,
        # 결측치 계산 기간 시작일 // 오늘 기준 48개월 전
        'obs_min_date_miss' : miss_min_date,
        # 결측치 계산 기간 종료일 // 오늘 기준 3개월 전
        'obs_max_date_miss' : end_date,
        # 데이터 필수 가용기간 시작일 // 오늘 기준 30 개월 전
        'obs_min_date' : prev_yrs,
        # 데이터 필수 가용기간 종료일 // 오늘 기준 9 개월 전
        'obs_max_date' : prev_half_yr,
        # 상관계수 계산 기간 시작일
        'corr_start_date' : '2015-01-01',
        # 상관계수 계산 기간 종료일 // 오늘 기준 9 개월 전
        'corr_end_date' : prev_half_yr,
        # 최빈값 비중 cutoff
        'mod' : 40,
        # 결측치 비중 cutoff
        'miss' : 30,
        'voting_cutoff' : 1, ## 안씀
        'corr_threshold' : 1, ## 안씀
        'gdelt_flag' : False,
        'path_log' : path_LOG_today
    }
    
    '''
    ######################
    3) 전처리 대상 파일 선택
    ######################
    '''    
    # 전처리 할 원장 목록
    ## hardcoded
    ## 2024-04-09 update: raw_file_name_list에서 MV_D, MV_M 제거
    raw_file_name_list = ['INV_BONDS','INV_CERTIFICATES','INV_COMMODITIES','INV_CURRENCIES','INV_ETFS','INV_FUNDS','INV_FXFUTURES','INV_INDICES','INV_STOCKS','FRED_D','FRED_W','FRED_M','FRED_Q','GDELT_GKG_D','BOK_D','BOK_M','EIA_D','INFO_D']

    src1s = list(map(lambda x : x.split('_')[0], raw_file_name_list))
    src2s = list(map(lambda x : x.split('_')[1], raw_file_name_list))

    # 각 원장의 데이터 주기
    freq_list = [s if s in ['Q','M','W'] else 'D' for s in src2s]
    # 가격예측 원장의 COMMON/KOREX
    file_source_list = ['COMMON' if s not in ['BOK','INFO','INT'] else 'CRACK' if s =='INT' else 'KOREX'  for s in src1s]

    param_list = []
    df_list = []
    skipped = []
    lvis = []
    '''
    ######################
    4) 파일 별 전처리 준비
    ######################
    '''        
    for i in range(len(raw_file_name_list)):
        params_copy = params.copy()
        file_start = time.time()
        raw_file_name = raw_file_name_list[i]
        freq = freq_list[i]
        file_source = file_source_list[i]
        src1 = src1s[i]
        src2 = src2s[i]
        dlp.logger.info(raw_file_name+' start')
        var_meta_slice = var_meta[var_meta.SRC1 == src1s[i]]
        var_meta_slice = var_meta_slice[var_meta_slice.SRC2 == src2s[i]]
        
        ####### 4-1) 최신 Bulk 파일 Load
        path_RAW_TARGET = '{}{}/'.format(path_RAW,file_source)
        raw_ver = 'v'+prep.get_raw_ver(path_RAW_TARGET, raw_file_name, today_real)
        print(raw_file_name, raw_ver)
        df_log[raw_file_name] = raw_ver
        path_bulk = '{}{}/{}/BULK/'.format(path_RAW, file_source, raw_ver)
        path_file = '{}BULK_{}_{}.csv'.format(path_bulk, raw_file_name, raw_ver)

        params_copy['raw_file_name'] = raw_file_name
        params_copy['freq'] = freq
        
        ####### 4-1-1) 파일별 파라미터 설정
        ## GDELT의 경우 params_copy['gdelt_flag'] 부분만 변경됨
        if 'GDELT' in raw_file_name:
            params_copy['obs_min_date'] = prev_yrs
            params_copy['obs_max_date'] = prev_half_yr
            params_copy['miss'] = 30 
            params_copy['mod'] = 40
            params_copy['gdelt_flag'] = True 
        else:
            params_copy['obs_min_date'] = prev_yrs
            params_copy['obs_max_date'] = prev_half_yr
            params_copy['miss'] = 30
            params_copy['mod'] = 40
            params_copy['gdelt_flag'] = False
            
        ####### 4-1-2) 최신 Bulk 파일 DataFrame화
        if raw_file_name == 'INFO_D':
            df_raw = pd.read_csv(path_file, encoding = 'cp949')
        else:
            df_raw = pd.read_csv(path_file)

        if 'Unnamed: 0' in df_raw.columns:
            dlp.logger.info(path_file+' : Unnamed column detected!')
            df_raw.rename(columns  = {'Unnamed: 0':'DATE'}, inplace = True)
        df_raw.rename(columns  = {'DATE':'Date'}, inplace = True)
        
        ####### 4-2) Var_meta 기준 환율 사용 변수 list화
        ac_features = var_meta_slice.VAR_NAME.tolist()
        features_filt = [c for c in df_raw.columns if prep.get_org_var_name(c) in ac_features]
        if len(features_filt) == 0:
            print('skip ',raw_file_name)
            skipped.append(raw_file_name)
            continue
        else:
            features_filt = ['Date']+features_filt
            df_raw_filt= df_raw.loc[:,features_filt]
            df_raw_filt = df_raw_filt.dropna(axis = 0,how = 'all')
            print(len(df_raw_filt.columns), 'left')
            
            df_list.append(df_raw_filt)
            df_raw_filt.set_index('Date', inplace = True)
            lvi = df_raw_filt.apply(pd.Series.last_valid_index)
            lvis.append(lvi)
            df_raw_filt.reset_index(inplace = True)
            param_list.append(params_copy)

    for s in skipped:
        raw_file_name_list.remove(s)
        
    ####### 4-3) 파일-변수별 데이터 수집 정보 백업
    df_log_lvi = pd.DataFrame()
    for lvi, raw_file_name in zip(lvis, raw_file_name_list):
        df_lvi = pd.DataFrame(lvi).reset_index()
        df_lvi['SOURCE'] = raw_file_name
        df_lvi.columns = ['FEATURE_NAME', 'LAST_UPDATE', 'SOURCE']
        df_lvi = pd.merge(df_lvi, df_log.T.reset_index(), left_on = 'SOURCE', right_on = 'index', how = 'left')
        df_lvi.rename(columns = {0:'RAW_VER'}, inplace = True)
        freq = raw_file_name.split('_')[1] if raw_file_name.split('_')[1] in ['Q','M','W'] else 'D' 
        df_lvi['FREQ'] = freq
        df_lvi = df_lvi.loc[:,['SOURCE', 'RAW_VER','FREQ', 'FEATURE_NAME', 'LAST_UPDATE']]
        df_lvi['MISSING_DAYS'] =  [(pd.to_datetime(today)- pd.to_datetime(lud)).days if lud != None else 10000 for lud in df_lvi['LAST_UPDATE']]
        df_log_lvi = df_log_lvi.append(df_lvi, ignore_index = True)

    chemvix_features = var_meta_chemvix.VAR_NAME.tolist()
    df_log_lvi['CHEMVIX'] = ['Y' if prep.get_org_var_name(fn) in chemvix_features else 'N' for fn in df_log_lvi.FEATURE_NAME]
    df_log_lvi.to_csv('{}df_crawling_monitoring.csv'.format(path_LOG_opr_today))

    
    '''
    ####################
    5) 1차 전처리(파일별)
    ####################
    '''    
    pool=multiprocessing.Pool()
    prep_results = pool.starmap(prep.preprocess, zip(df_list, param_list))

    pool.close()
    pool.join()

    print('전처리 완료')
    for i in range(len(prep_results)):
        df_prep_result, df_outl_point, df_outl_var = prep_results[i]
        raw_file_name = raw_file_name_list[i]
        print(raw_file_name)
        df_prep_result.reset_index(inplace = True, drop = True)
        ####### DATE 칼럼명 통일
        df_prep_result.set_index('Date', inplace = True)
        df_prep_result.to_csv(path_done+'/BULK_'+raw_file_name+'.csv')

    bulk_lst = sorted(glob.glob(path_done+'BULK*.csv'))

    '''
    ####################
    6) 파일 병합
    ####################
    '''      
    df_prep_whole = pd.DataFrame(index = pd.date_range(start = '2015-01-01', end = today, freq = 'b').strftime('%Y-%m-%d'))
    date_index_list = sorted(set(df_prep_whole.index.tolist()))
    
    ## hardcoded
    var_meta_slice = var_meta[var_meta.FILTERED == 0]
    ac_features = var_meta_slice.VAR_NAME.tolist()

    for bulk_path in bulk_lst:
        df_bulk = pd.read_csv(bulk_path, index_col = 0)
        features_filt = [c for c in df_bulk.columns if prep.get_org_var_name(c) in ac_features]
        df_bulk = df_bulk.loc[:,features_filt]
        if 'INV_' in bulk_path:
            df_bulk = prep.remove_ohl(df_bulk)
        df_prep_whole = pd.merge(df_prep_whole, df_bulk, left_index = True, right_index = True, how = 'outer')

        
    '''
    #######################
    7) 해당분기 중요변수 추출
    #######################
    '''
    ####### 해당분기 중요변수 산출 결과 Load
    path_fs_20 = '{}20_pearson_result_2{}.csv'.format(path_fs,select_date)
    path_fs_80 = '{}80_pearson_result_2{}.csv'.format(path_fs,select_date)
    
    df_fs_rslt_20 = pd.read_csv(path_fs_20, index_col = 0, encoding = 'cp949')
    df_fs_rslt_80 = pd.read_csv(path_fs_80, index_col = 0, encoding = 'cp949')
    
    ####### 변경 변수

    query_datetime=pd.to_datetime(today)+timedelta(hours=15)

    if objective == 'Predict': # 예측 목적이면 저번주 금요일자
        mfsr_dummy=ManageFSResults(query_time=query_datetime,m_what='M+1')
        query_datetime=mfsr_dummy.get_prev_week_friday(query_datetime)
        
    elif objective == 'Retrain': #재학습 목적이면 오늘자 (금요일에만)
        pass

    mfsr_m1=ManageFSResults(query_time=query_datetime,m_what='M+1')
    mfsr_m4=ManageFSResults(query_time=query_datetime,m_what='M+4')

    drop_vars_m1=mfsr_m1.get_drop_vars()
    drop_vars_m4=mfsr_m4.get_drop_vars()

    df_fs_rslt_20=df_fs_rslt_20[~df_fs_rslt_20['col'].isin(drop_vars_m1)]
    df_fs_rslt_80=df_fs_rslt_80[~df_fs_rslt_80['col'].isin(drop_vars_m4)]

    ####### 변경 변수    

    ####### 전체 변수셋에서 M+1, M+4 중복변수 제거
    whole_org_vars = sorted(set(prep.get_org_var_name(x) for x in df_prep_whole.columns))
    df_fs_rslt_20['org_col'] = [prep.get_org_var_name(c) for c in df_fs_rslt_20['col']]
    df_fs_rslt_80['org_col'] = [prep.get_org_var_name(c) for c in df_fs_rslt_80['col']]
    df_fs_rslt_20 = df_fs_rslt_20[df_fs_rslt_20['org_col'].isin(whole_org_vars)]
    df_fs_rslt_80 = df_fs_rslt_80[df_fs_rslt_80['org_col'].isin(whole_org_vars)]      

    ####### 중요변수 선택(M+1:상위 70 / M+4:상위 30)
    _, df_feat_imp_20 = prep.get_feat(None, df_fs_rslt_20, var_meta, 70)
    _, df_feat_imp_80 = prep.get_feat(None, df_fs_rslt_80, var_meta, 30)
   
    imp20 = [prep.get_org_var_name(c) for c in df_feat_imp_20.Field]
    imp80 = [prep.get_org_var_name(c) for c in df_feat_imp_80.Field]
    imp = list(set(imp20+ imp80))

    imp_cols = []
    for c in df_prep_whole.columns:
        if prep.get_org_var_name(c) in imp:
            imp_cols.append(c)

    collected = set([ic.split('_')[0] for ic in imp_cols])
    df_log['IMP'] = set(imp) == collected
    df_log.to_csv('{}prep_status.csv'.format(path_LOG_opr_today))

    df_log_lvi['IMP'] = ['Y' if fn in imp_cols else 'N' for fn in df_log_lvi.FEATURE_NAME]
    df_log_lvi.sort_values(['IMP','MISSING_DAYS'], ascending = [False, False], inplace = True)
    df_log_lvi.reset_index(inplace = True, drop = True)
    df_log_lvi.to_csv('{}df_crawling_monitoring.csv'.format(path_LOG_opr_today))


    ####### 중요변수 Load and Select
    df_imp = df_prep_whole.loc[:,imp_cols] 

    ####### 원천 정보 생성
    col_info_df = pd.DataFrame(df_imp.columns, columns = ['VAR_NAME'])
    col_info_df['ORG_VAR_NAME'] = [prep.get_org_var_name(x) for x in col_info_df['VAR_NAME']]
    col_info_df = pd.merge(col_info_df, var_meta[['VAR_NAME', 'SRC1', 'SRC2','FREQ']].rename(columns = {'VAR_NAME' : 'ORG_VAR_NAME'}), how = 'left', on = 'ORG_VAR_NAME')
    col_info_df['SRC'] = col_info_df.apply(lambda x : '_' +x['SRC1'] + '_' + x['SRC2'], axis = 1)

    '''
    #######################
    8) 파생변수 생성
    #######################
    '''
    ####### 8-1) 파생변수 생성 및 병합
    ## 기술적 파생변수 목록(뭘만드는지) - prep.get_ti3
    data_ti, df_add7, ti_only = prep.generate_derived_var_new(df_imp, df_imp, col_info_df[['VAR_NAME','SRC']])

    print(data_ti.shape, df_add7.shape, ti_only.shape)
    print('df_merge shape : ',df_imp.shape)
    ti_only.to_csv('{}ti_only_v{}.csv'.format(path_LOG_opr_today,today))
    df_whole = pd.merge(df_imp, ti_only, left_index = True, right_index = True, how = 'outer')

    ####### 8-2)  gdelt 파생변수 생성 및 병합
    gdelt_count = len([c for c in df_imp.columns if 'GDELT$' in c])

    if gdelt_count != 0:
        select_feat_gdelt = prep.create_select_feat_gdelt(path_done)
        gkg_ti, df_gkg = prep.generate_gdelt_var(df_imp, select_feat_gdelt)
        df_gkg.to_csv('{}df_gkg_v{}.csv'.format(path_LOG_opr_today,today))
        df_whole_gdelt = pd.merge(df_whole, df_gkg, left_index = True, right_index = True, how = 'outer')
    else:
        df_whole_gdelt = df_whole.copy()
    df_whole_gdelt.to_csv(path_done+'df_imp_ti_v'+today+'.csv')
    df_whole_gdelt.index  = pd.to_datetime(df_whole_gdelt.index)
    df_whole_gdelt = prep.remove_missing_renew(df_whole_gdelt)# ??


    ####### log 함수 내에 EDA함수 실행을 위한 dummy param    
    params = {
        'freq' : 'D',
        'obs_start_date' : '2015-01-01',
        'obs_end_date' : today,
        'obs_min_date_miss' : '2015-01-01' ,
        'obs_max_date_miss' : '2015-01-31',
        'obs_min_date' : '2016-02-01',
        'obs_max_date' : '2016-03-01',
    }

    '''
    #######################
    9) 2차 전처리
    #######################
    '''    
    ####### 9-1) Log 처리 및 이상치 처리 
    #######     + 전처리 로직간 중간 산출 파일 path_log에 저장
    df_whole_log, skew_tot, eda = prep.log_action(df_whole_gdelt, params)
    df_whole_log.to_csv('{}df_whole_log_v{}.csv'.format(path_LOG_opr_today,today))
    df_whole_log_anom = prep.anomy_replace(df_whole_log)

    pd.DataFrame(skew_tot).to_csv('{}skew_tot_v{}.csv'.format(path_LOG_opr_today,today))
    eda.to_csv('{}eda_ti_v{}.csv'.format(path_LOG_opr_today,today))
    
    ####### 9-2) 로버스트 스케일링
    df_scaled = prep.scale_daily(df_whole_log_anom, select_date) 
    df_scaled.to_csv('{}df_scaled_v{}.csv'.format(path_LOG_opr_today,today))

    '''
    #####################################
    10) 3차 전처리 / M+1, M+4 중요변수 저장
    #####################################
    '''        
    ####### 10-1) select 된 변수에 한에서 이상치 처리(3차 전처리)
    df_feat_imp = sorted(set(df_feat_imp_20.Field.tolist() +  df_feat_imp_80.Field.tolist()))
    df_scaled_seletced = df_scaled[df_feat_imp].copy()
    
    ## index checking 가끔 index가 중복되는 경우가 있음
    df_scaled_seletced = df_scaled_seletced.loc[date_index_list]    
    df_scaled_seletced.to_csv('{}df_scaled_seletced_v{}.csv'.format(path_LOG_opr_today,today))
    
    ## hardcoded
    df_input_20, _ = prep.get_feat(df_scaled_seletced, df_fs_rslt_20, var_meta, 70)
    df_input_80, _ = prep.get_feat(df_scaled_seletced, df_fs_rslt_80, var_meta, 30)

    m_what_lst = ['M+1', 'M+4']
    df_input_lst = [df_input_20, df_input_80]
    for idx, m_what in enumerate(m_what_lst):
        shift = 20 if m_what == 'M+1' else 80
        df_input_temp = df_input_lst[idx].copy()
        df_input_temp = df_input_temp.loc[~df_input_temp.index.duplicated(keep='last')]
        for col in df_input_temp.columns:    
            df_input_temp[col] = prep.gaussian_replace(df_input_temp, col, replace_na = True, apply_diff = True)
            df_input_temp[col] = prep.gaussian_replace(df_input_temp, col, replace_na = True, apply_diff = False)
            
        ####### 10-2) 모델 Input 데이터 저장
        df_input_temp.to_csv('{}df_input_{}_v{}.csv'.format(path_done, m_what, today))

    df_log['status'] = 1
    df_log.to_csv('{}prep_status.csv'.format(path_LOG_opr_today))
    end = time.time()

else:
    print(f"{today}'S DONE ALREADY DONE'")
