# -*- coding: utf-8 -*-


"""
###############################
0. 라이브러리 임포트
###############################
"""
import pandas as pd
import numpy as np
import datetime as dtme
import matplotlib.pyplot as plt
import os
import dlp
import time
import glob
import warnings
warnings.filterwarnings(action='ignore')

## 시간관련 패키지 import
from datetime import datetime
from datetime import timedelta
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BDay

## 기타 패키지 import
from functools import reduce
from tqdm import tqdm
from math import *

## 내부 패키지 모듈 import
import sys
sys.path.append('./src/chemvix')
sys.path.append('./src/common')

import DBHelper_AC as dbh
import ac_preprocess_util as prep
import chemvix_preprocess_rf_kde as cvix_prep


'''
###########################
1. 경로 설정 및 실행일 설정
###########################
'''


##### 날짜 받아오기
real_today = sys.argv[1] # 모델 실행일자

##### target db 설정
destination = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

if destination==1:
    ##### dataset paths 이름 tag // 경로 설정
    path_PRE = dlp.dataset_paths['PREP']+'/data/prep/' #DX_환율예측_전처리
    path_NOPRE =  dlp.dataset_paths['RAW'] + '/data/COMMON/' #가격예측_원장
    path_NAP = dlp.dataset_paths['RAW'] + '/data/CRACK/' #가격예측_원장 Crack
    path_MODEL = dlp.dataset_paths['AML'] #DX_환율예측_운영

else:
    ##### dataset paths 이름 tag // 경로 설정
    path_PRE = dlp.dataset_paths['PREP_D']+'/data/prep/' #DX_환율예측_전처리
    path_NOPRE =  dlp.dataset_paths['RAW'] + '/data/COMMON/' #가격예측_원장
    path_NAP = dlp.dataset_paths['RAW'] + '/data/CRACK/' #가격예측_원장 Crack
    path_MODEL = dlp.dataset_paths['AML_D'] #DX_환율예측_운영


'''
###############
2. ChemVIX 산출
###############
'''

##############################
# 2.1 empty_date check
# #############################
empty_date_lst = cvix_prep.check_empty_dates('CV_DAILY_SUMM_ABS', real_today, target_db = destination, check_length = 20)
print("Today's Real Date: " + real_today)

for empty_date in empty_date_lst:
    
    ##############################
    # 2.2 경로 설정 및 Date 세팅
    ##############################
    ##### date setting
    ## 레벨 산출 기준 THRSHLD 기간을 수정할 수 있음(현재는 과거 5년 ~ 해당 분기 직전까지의 데이터로 레벨 산출 기준을 산출함)
    ## hardcoded
    yesterday = pd.to_datetime(empty_date) - BDay(1)
    yesterday = yesterday.strftime("%Y-%m-%d")
    
    _5yrs_ago = pd.to_datetime(empty_date) - pd.DateOffset(years = 5) - pd.DateOffset(months = 6) 
    _5yrs_ago = _5yrs_ago.strftime("%Y-%m-%d")


    ##### date_list 생성
    df_date = pd.DataFrame(pd.date_range(_5yrs_ago, empty_date), columns = ['DATE']).astype(str)
    df_date = df_date.sort_values(by = 'DATE')
    df_date = cvix_prep.biz(df_date) #biz date만 가져옴
    date_lst = df_date.DATE.tolist()

    print('Empty Date: ' + empty_date)
    print('5 Yrs Ago: ' + _5yrs_ago)

    ##### Chem VIX Path 저장 및 Import 경로 설정
    ChemVIX_path = path_MODEL + f'/ChemVIX_ABS/RTRN/{real_today}/{empty_date}/'
    ChemVIX_path_raw = f'{ChemVIX_path}RAW'
    ChemVIX_path_lv = f'{ChemVIX_path}LV'
    ChemVIX_path_matrix = f'{ChemVIX_path}MAT'

    path_lst = [ChemVIX_path,  ChemVIX_path_raw, ChemVIX_path_lv, ChemVIX_path_matrix]
    for path in path_lst:
        if not os.path.exists(path):                    
            os.makedirs(path)
            print(f'{path} created')

    ##### ChemVIX Meta Import eta Fnl
    #meta_fnl = pd.read_csv(path_MODEL + '/ChemVIX_ABS/PRE/ChemVIX_ALL_META_250403.csv', index_col = 0) ## 2025.04.03 변경
    meta_fnl = pd.read_csv(path_MODEL + '/ChemVIX_ABS/PRE/ChemVIX_ALL_META_250701.csv', index_col = 0) ## 2025.06.30 변경
    meta_fnl = meta_fnl[meta_fnl.USE_YN == 'Y'].reset_index(drop = True)
    print('Load META')

    #################################
    # 2.3 STEP i. Raw data set import
    #################################
    ###### 원/달러 종가 데이터
    df_target = dbh.select_data('TARGET', destination)
    USDKRW_var_name = meta_fnl[meta_fnl.SRC == 'TARGET'].VAR_NAME.unique().item()
    df_TARGET = df_target[['DATE', 'USDKRW']].rename(columns = {'USDKRW' : USDKRW_var_name})

    df_folder_target = pd.DataFrame( columns = ['DATE', 'FOLDER_NM'], index = ['TARGET'])
    df_folder_target.loc['TARGET', 'DATE'] = df_TARGET.DATE.max()
    df_folder_target.loc['TARGET', 'FOLDER_NM'] = 'df_TARGET'

    ###### AI 가격예측 원장 (납사)
    src_lst = meta_fnl[meta_fnl.CTGRY_v2 == 'Naphtha'].SRC.unique().tolist() #INT_DAILY

    nap_folder_lst = [folder[1:] for folder in os.listdir(path_NAP) if 'v' in folder and 'sample' not in folder] #날짜, empty_date로 자르지 않고 최신 파일 가져옴
    nap_folder_lst = sorted(nap_folder_lst, reverse = True) #가장 최신 날짜부터

    df_folder_nap = pd.DataFrame() #납사 참조 파일 기록

    for src_nm in src_lst:
        for folder in nap_folder_lst:
            print(folder)
            csv_file = f'BULK_{src_nm}_v{folder}.csv'
            nap_path = os.listdir(path_NAP + f'v{folder}/')

            if 'BULK' in nap_path:
                nap_path_ = os.listdir(path_NAP + f'v{folder}/BULK/') #TBD(NEXTPHASE) : 경로 수정 시 변경 필요

                if csv_file in nap_path_: 
                    locals() ['df_' + src_nm] = pd.read_csv(path_NAP + f'v{folder}/BULK/{csv_file}')
                    df_folder_nap.loc[src_nm, 'DATE'] = folder
                    df_folder_nap.loc[src_nm, 'FOLDER_NM'] = csv_file
                    break

    print('Load Naphtha Files (NOPRE)')

    ###### DX환율_전처리_개발 (Crawl)
    set_meta = set(meta_fnl.SRC.unique()) 
    set_excpt = set(['INT_DAILY', 'PRED', 'TARGET'])
    src_lst_ = list(set_meta.difference(set_excpt))

    crawl_folder_lst = [folder[4:] for folder in os.listdir(path_PRE) if 'DONE' in folder] #folder dates
    crawl_folder_lst = sorted(crawl_folder_lst, reverse = True)

    df_folder_crawl = pd.DataFrame() #Crawl 참조 파일 기록

    for src_nm_ in src_lst_:
        print(src_nm_)
        for folder_ in crawl_folder_lst:
            print(folder_)   
            csv_file_ = 'BULK_' + src_nm_ + '.csv' #TBD(NEXTPHASE) : 경로 수정 시 변경 필요
            crawl_path = os.listdir(path_PRE + f'DONE{folder_}')

            if csv_file_ in crawl_path: 
                locals() ['df_' + src_nm_] = pd.read_csv(path_PRE + f'DONE{folder_}/{csv_file_}')
                df_folder_crawl.loc[src_nm_, 'DATE'] = folder_
                df_folder_crawl.loc[src_nm_, 'FOLDER_NM'] = csv_file_
                break    

    print('Load Crawled Files (PRE)')

    ###### 원/달러 예측 데이터 (PRED)
    df_pred_pre = dbh.select_data('DCMB_PRED_RSLT', dest = destination, between_field_nm='', )
    df_pred_pre_ = df_pred_pre.copy()[['PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'UPDATE_DATE']]
    df_pred_pre_ = df_pred_pre_[(df_pred_pre_.PRED_TARGET_POINT == 'M+1') & (df_pred_pre_.PRED_DATE <= empty_date) & (df_pred_pre_.PRED_DATE >= _5yrs_ago)]
    df_pred_pre_ = df_pred_pre_.sort_values(by = 'UPDATE_DATE', ascending = True) #가장 최근 row가 아래로 가도록
    df_pred_pre_ = df_pred_pre_.drop_duplicates(subset = ['PRED_DATE', 'PRED_TARGET_DATE'], keep = 'last') #PRED DATE와 PRED TARGET DATE가 중복일경우 가장 마지막 row만 남김

    df_folder_pred = pd.DataFrame(index = ['PRED'], columns = ['DATE', 'FOLDER_NM'])
    df_folder_pred.loc['PRED', 'DATE'] = df_pred_pre_.PRED_DATE.max()
    df_folder_pred.loc['PRED', 'FOLDER_NM'] = 'DCMB_PRED_RSLT'

    df_PRED = pd.DataFrame(df_pred_pre_.groupby(['PRED_DATE']).PRED_VAL.mean())
    df_PRED = df_PRED.rename(columns = {'PRED_VAL' : 'PRED'})
    df_PRED.index.name = 'DATE'
    df_PRED = df_PRED.reset_index()
    print('Load PRED Files (PRE)')

    ###### 각 date별 LAST DATE정보 저장 - 파일 날짜 및 이름 정보 저장
    df_folder = pd.concat([df_folder_target, df_folder_nap, df_folder_crawl, df_folder_pred])
    df_folder.to_csv(ChemVIX_path_raw + '/LAST_CRAWL_DATE.csv')


    #################################
    # 2.4 데이터 전처리 // 어디에 없는건지 왜없는건지?
    #################################
    ###### ChemVIX meta 기준 변수 Filtering
    gb_df_lst = [] #필요 df 모음
    var_drop_lst = [] #없는 변수 모음

    src_lst_ex = set(df_folder.index) #존재하는 SRC 모음
    src_lst_nex = set_meta - set(df_folder.index) #필요하지만 존재하지 않는 SRC 모음
    var_drop_src_lst = meta_fnl[meta_fnl.SRC.isin(list(src_lst_nex))].VAR_NAME.tolist() #필요하지만 존재하지 않는 SRC 내 필요 변수 모음

    #존재하지 않는 SRC 프린트
    for src_nm_nex in src_lst_nex: print('crawling issue: src ' + src_nm_nex + ' does not exist')

    #SRC별 필요 변수만 가져오기
    empty_df_dict = {}
    for src_nm in tqdm(src_lst_ex):

        df_tmp = locals()['df_' + src_nm]
        if df_tmp.shape[0] == 0:
            empty_df_dict[src_nm] = df_tmp
            print(f"{src_nm} is empty")
            continue
    
        df_tmp = cvix_prep.colnmchg(df_tmp)
        df_tmp = cvix_prep.DATE_name_chg(df_tmp)

        #필요 변수 리스트 생성
        df_var_lst = list(meta_fnl[meta_fnl.SRC == src_nm].VAR_NAME.unique())

        #그 중 크롤링된 변수 리스트 생성
        var_tmp_lst = []
        var_tmp_drop_lst = []
        for j in df_var_lst:
            if j in df_tmp.columns: var_tmp_lst.append(j)
            else: 
                var_tmp_drop_lst.append(j) #SRC 내 필요하지만 존재하지 않는 변수 모음
                print('crawling issue: var ' + j + ' does not exist in src ' + src_nm)  
                #TBD(NEXTPHASE) : Crawling issue 있을 경우 에러 내야 함 > 현 Phase 내 Crawling 미완료로 예외처리

        var_tmp_lst.insert(0,'DATE')

        #크롤링된 변수 리스트 
        df_tmp = df_tmp[var_tmp_lst]

        gb_df_lst.append(df_tmp)
        var_drop_lst = var_drop_lst + var_tmp_drop_lst #필요하지만 존재하지 않는 변수 전체 모음
        
    '''
    var_drop_lst
    : 'INV$VFTSE' -->  영국 VIX, 수집안됨 유럽 VIX를 보간해서 사용
    : 'INV$GCC1', 'INV$GCC2', 'INV$GCC3', --> 2024.03.29이내 수집예정
    '''    
    
    var_drop_lst.insert(0, 'DATE')
    var_drop_lst = var_drop_lst + var_drop_src_lst


    ###### 데이터 크롤링 이슈로 var_drop_lst 변수를 옛날 데이터에서 가져옴
    raw_bulk = pd.read_csv(path_MODEL + '/ChemVIX_ABS/PRE/ChemVIX_raw_bulk_221128.csv') 
    raw_bulk = raw_bulk[var_drop_lst]
    print('no of dataframes to be merged before bulk:' + str(len(gb_df_lst)))
    gb_df_lst_ = gb_df_lst + [raw_bulk]
    print('no of dataframes to be merged after bulk:' + str(len(gb_df_lst_)))
    raw_pre = reduce(lambda left, right: pd.merge(left, right, on = 'DATE', how = 'left'), gb_df_lst_)

    raw_inter = pd.DataFrame()

    for col in raw_pre.columns:
        cnt = len(raw_pre) - raw_pre[col].isnull().sum()
        if cnt >= 4:
            raw_inter[col] = raw_pre[col].interpolate(method = 'linear')
        else:
            raw_inter[col] = raw_pre[col] #정보량이 3 이하일 경우 interpolation 실행 불가

    raw_inter['DATE'] = raw_pre['DATE']
    raw_inter = raw_inter.bfill()
    raw_inter = raw_inter.ffill()

    raw_inter = pd.merge(df_date, raw_inter, on = 'DATE', how = 'left')
    raw_inter = raw_inter.set_index('DATE') 

    ###### 이상치 처리 
    keep_date = raw_inter.reset_index()['DATE'].copy()
    raw_inter.index = (pd.to_datetime(x) for x in raw_inter.index)
    for col in raw_inter.columns:
        raw_inter[col] = prep.gaussian_replace(raw_inter,col, replace_na = True)
    raw_inter.index = keep_date
    
    if raw_inter.isnull().sum().sum() == 0:
        print('Preprocess Complete')
    else:
        print('Preprocess Incomplete')        


    #################################################
    # 2.4 FinanceRaw, MaterialRaw, DerivativeRaw 생성
    #################################################
    
    #################################################
    # 2.4.1 Finance Raw (raw1) 생성
    #################################################    
    lst1 = meta_fnl[meta_fnl.MATRIX_TYPE == 1].VAR_NAME.tolist() #113
    lst1_unq = meta_fnl[meta_fnl.MATRIX_TYPE == 1].VAR_NAME.unique().tolist() #110
    lst1_recp = meta_fnl[meta_fnl.DIRCTN == 'Y'].VAR_NAME.tolist() # 역수필요 변수, 
    # ▶ 'INV$DXY', 'BOK$731Y003$0000003$D', 'BOK$731Y001$0000012$D', 'BOK$731Y001$0000003$D', 'BOK$731Y001$0000037$D', 'BOK$731Y001$0000002$D', 'BOK$731Y001$0000053$D'
    

    raw1 = raw_inter.copy()[lst1_unq]
    for col in lst1_unq:
        cnt = lst1.count(col)

        if (col in lst1_recp) & (cnt == 1): #역수만 필요함
            print(col)
            col_v2 = meta_fnl[(meta_fnl.VAR_NAME == col)].VAR_NAME_new.values.item()
            print('reciprocal var: ' + col_v2)
            raw1 = raw1.rename(columns = {col:col_v2})
            raw1[col_v2] = 1/raw1[col_v2]

        elif (col in lst1_recp) & (cnt == 2): #기존, 역수 모두 필요함
            col_v2 = meta_fnl[(meta_fnl.VAR_NAME == col) & (meta_fnl.DIRCTN.isnull())].VAR_NAME_new.values.item()
            col_rcp = meta_fnl[(meta_fnl.VAR_NAME == col) & (meta_fnl.DIRCTN == 'Y')].VAR_NAME_new.values.item()
            print('original var: ' + col_v2 + ' -> reciprocal var: ' + col_rcp)
            raw1[col_rcp] = 1/raw1[col] #역수 변수 생성
            raw1 = raw1.rename(columns = {col:col_v2}) #기존 변수 이름 바꾸기

        else : 
            col_v2 = meta_fnl[(meta_fnl.VAR_NAME == col)].VAR_NAME_new.values.item()
            raw1 = raw1.rename(columns = {col:col_v2})
            
    ###### Finance Raw 저장
    raw1.to_csv(ChemVIX_path_raw + '/FinanceRaw.csv', encoding = 'utf-8-sig')
    print('Finance Raw Generation Complete')


    #################################################
    # 2.4.2 Material Raw (raw2) 만들기
    #################################################  
    lst2 = meta_fnl[meta_fnl.MATRIX_TYPE == 2].VAR_NAME.tolist()
    lst92 = meta_fnl[meta_fnl.MATRIX_TYPE == 92].VAR_NAME.tolist()

    raw2 = raw_inter.copy()[lst2]
    raw92 = raw_inter.copy()[lst92]

    #환율을 곱하여 단위를 맞춰야 하는 변수 모음
    #usdinr_lst = ['INV$MMIC1', 'INV$MGPLC1', 'INV$MAXC1', 'INV$MNKC1']
#    usdcny_lst = ['INV$SNIC1']
    
    #usdinr_lst = ['INV$MNKC1']
    
    #질량/부피 등의 단위를 맞춰야 하는 변수 모음
    ## hardcoded
#     raw2['MV$LME$LMESCA3M'] = raw2['MV$LME$LMESCA3M']/2204.62 #2204.62 pound = 1000 kg
#     raw2['MV$LME$LMESCAC'] = raw2['MV$LME$LMESCAC']/2204.62 #2204.62 pound = 1000 kg
    #raw2['INV$MMIC1'] = raw2['INV$MMIC1']*28.3495/10 #28.3495 gram = 1 ounce #1 gold mini = 10 g
    #raw2['INV$MAXC1'] = raw2['INV$MAXC1']*28.3495/8 #28.3495 gram = 1 ounce #1 gold guinea = 8g
    #raw2['INV$MGPLC1'] = raw2['INV$MGPLC1']*28.3495 #28.3495 gram = 1 ounce
    #raw2['INV$MNKC1'] = raw2['INV$MNKC1']*1000 # 1ton = 1000kg
    
    
    ## hardcoded
#     for col in usdinr_lst:
#         try: raw2[col] = raw2[col]/raw92['INV$USDINR'] #TBD(NEXTPHASE) : Crawling issue 있을 경우 에러 내야 함 > 현 Phase 내 Crawling 미완료로 예외처리
#         except: 
#             raw2[col] = raw2[col]/70.1 # 2015.01.01 - 2022.11.13 usdinr mean 수기 계산
#             print("crawling issue: var usdinr does not exist")
#     for col in usdcny_lst:
#         try: raw2[col] = raw2[col]/raw92['INV$USDCNY'] #TBD(NEXTPHASE) : Crawling issue 있을 경우 에러 내야 함 > 현 Phase 내 Crawling 미완료로 예외처리
#         except: 
#             raw2[col] = raw2[col]/6.66 # 2015.01.01 - 2022.11.13 usdcny mean 수기 계산  
#             print("crawling issue: var usdcny does not exist")
            
    ###### Material Raw 저장
    raw2.to_csv(ChemVIX_path_raw + '/MaterialRaw.csv' )
    print('Material Raw Generation Complete')

    
    
    #################################################
    # 2.4.3 DerivativeRaw (raw3) 만들기
    ################################################# 
    ######영국 VIX (GB_VIX_fnl)
    #영국 VIX는 존재하지 않으므로 유럽 VIX를 선형보간하여 사용
    lst91 = meta_fnl[meta_fnl.MATRIX_TYPE == 91].VAR_NAME.tolist()
    fitted_params = np.load(path_MODEL + '/ChemVIX_ABS/PRE/UK_VIX_coeff.npy') #유럽 VIX 선형보간 계수 (2015.01.01 ~ 2019.06.27 기간의 유럽 VIX와 영국 VIX fit)

    p = fitted_params[0]
    q = fitted_params[1]
    # 영국 VIX = p x 유럽 VIX + q
    x_all = raw1['유럽_INV$V2TX']
    x_aft_all = p*x_all + q
    x_aft_pre = pd.DataFrame(x_aft_all).set_axis(['영국_VIX'] , axis = 'columns') 

    # TBD(NEXTPHASE) : Crawling issue 있을 경우 에러 내야 함 > 현 Phase 내 Crawling 미완료로 예외처리 
    if len(lst91) == 0:
        print('crawling issue: var VFTSE does not exist')
        GB_VIX_fnl = x_aft_pre 

    else:
        VFTSE = raw_inter.copy()[lst91]

        VFTSE_pre = VFTSE[VFTSE.index < '2019-06-28'].set_axis(['영국_VIX'] , axis = 'columns')
        x_aft_pre = x_aft_pre[x_aft_pre.index > '2019-06-27'].set_axis(['영국_VIX'] , axis = 'columns')

        GB_VIX_fnl = pd.concat([VFTSE_pre, x_aft_pre])

    print('UK VIX Generation Complete')

    ###### 장단기금리차 (by_10_2)
    # 10년물 금리 - 2년물 금리로, 작을수록 리스크가 커짐
    #10년물, 2년물 채권 var lst 만들기 > 채권 변수가 하나라도 없을 경우 장단기 금리차 계산 자체가 불가하므로 에러가 나는 형태
    var_lst_10_by = meta_fnl[meta_fnl.DESC.str.contains('10-Year|10년')].VAR_NAME_new.tolist()
    var_lst_10_by = sorted(var_lst_10_by)
    var_lst_2_by = meta_fnl[meta_fnl.DESC.str.contains('2-Year')].VAR_NAME_new.tolist()
    var_lst_2_by = sorted(var_lst_2_by)

    by_10 = raw1[var_lst_10_by].rename(columns = lambda c: c.split('_')[0] + '_채권_장단기금리차')
    by_2 = raw1[var_lst_2_by].rename(columns = lambda c: c.split('_')[0] + '_채권_장단기금리차')

    by_10_2_tmp = by_10 - by_2

    by_col_lst_unq = by_10_2_tmp.columns.unique().tolist()
    by_10_2 = pd.DataFrame(index = by_10_2_tmp.index, columns = by_col_lst_unq)

    ######유럽 장단기 금리차 평균
    for col in by_col_lst_unq:
        if col == '유럽_채권_장단기금리차' : by_10_2[col] = by_10_2_tmp[col].mean(axis = 1) #유럽_채권_장단기금리차 하드코딩 (유럽은 여러 나라 장단기 금리차의 평균을 사용)
        else: by_10_2[col] = by_10_2_tmp[col]

    print('장단기 금리차 Generation Complete')

    ###### 선현물가격차 (com_diff)
    # Material lst
    ctgry_lst = meta_fnl[meta_fnl.MATRIX_TYPE == 2].CTGRY_v2.unique().tolist()
    ctgry_lst.remove('Natural Gas') #Natural Gas는 현물가 데이터가 없어 선현물가격차 가중을 사용하지 않음

    com_diff = pd.DataFrame(index = df_date.DATE)
    com_diff.index.name = 'DATE'

    lst1_mean_ = []
    lst0_mean_ = []

    for ctgry in ctgry_lst:
        print(ctgry)

        ctgry_var_lst_1 = meta_fnl[(meta_fnl.CTGRY_v2 == ctgry) & (meta_fnl.PRD.isin([2.5, 3.0, 4.0]))].VAR_NAME.tolist() # 선물 기준 : 2.5, 3, 4개월물, meta_fnl PRD 컬럼 참조
        ctgry_var_lst_0 = meta_fnl[(meta_fnl.CTGRY_v2 == ctgry) & (meta_fnl.FUTURE == 0)].VAR_NAME.tolist() # FUTURE == 0 : 현물

        print(ctgry_var_lst_1)
        print(ctgry_var_lst_0)

        df_tmp_1 = raw2[ctgry_var_lst_1]
        df_tmp_0 = raw2[ctgry_var_lst_0]

        if len(df_tmp_1.columns) != 1: 
            df_tmp_1['선물_MEAN'] = df_tmp_1.mean(axis=1)

        else: 
            df_tmp_1 = df_tmp_1.set_axis(['선물_MEAN'] ,axis = 1)

        if len(df_tmp_0.columns) != 1: 
            df_tmp_0['현물_MEAN'] = df_tmp_0.mean(axis=1)

        else: 
            df_tmp_0 = df_tmp_0.set_axis(['현물_MEAN'] ,axis = 1)

        lst1_mean_.append(df_tmp_1)
        lst0_mean_.append(df_tmp_0)

        main_ctgry = meta_fnl[meta_fnl.CTGRY_v2 == ctgry].CTGRY.unique().item()  

        com_diff[main_ctgry + '_' + ctgry + '_선현물가격차'] = abs(df_tmp_1['선물_MEAN'] - df_tmp_0['현물_MEAN'])  

    print('선현물 가격차 Generation Complete') 
    
    ###### Derivative Raw 저장
    df_list = [GB_VIX_fnl, by_10_2, com_diff]
    raw3 = reduce(lambda left, right: pd.merge(left, right, left_index = True, right_index = True), df_list)
    raw3.to_csv(ChemVIX_path_raw + '/DerivativeRaw.csv', encoding = 'utf-8-sig')

    print('Derivative Raw Generation Complete')
    
    
    ###### 생성한 raw1, raw2, raw3의 index가 잘 맞는지 확인
    if (raw1.index == raw2.index).all():
        if (raw2.index == raw3.index).all(): print('no index error')
        else: print('index error')
    else: print('index error')

        
    #################################################
    # 2.4.4 변화율 raw 생성
    #################################################         
    ###### USE_YN Y만 가져오기
    take_lst1 = meta_fnl[(meta_fnl.MATRIX_TYPE == 1) & (meta_fnl.USE_YN == 'Y')].VAR_NAME_new.unique().tolist() # 113
    take_lst2 = meta_fnl[(meta_fnl.MATRIX_TYPE == 2) & (meta_fnl.USE_YN == 'Y')].VAR_NAME.unique().tolist() # 65

    raw1 = raw1[take_lst1] # 113
    raw2 = raw2[take_lst2] # 65
    

    ###### 변화율 raw 생성
    df_list = [raw1, raw3[['영국_VIX']]]
    raw_total = reduce(lambda left, right : pd.merge(left , right, left_index = True, right_index = True, how='left'), df_list)

    raw4p_df_lst = []
    pct_name_lst = ['_변화율', '_WoW변화율','_MoM변화율', '_2MoM변화율']

    for idx, period in enumerate([1,10,20,40]):
        cal_pct = cvix_prep.get_pctchg_mean(raw_total, period).bfill()
        cal_pct.columns = [x+pct_name_lst[idx] for x in cal_pct.columns]
        raw4p_df_lst.append(cal_pct)

    raw4p = reduce(lambda left, right : pd.merge(left , right, left_index = True, right_index = True, how='left'), raw4p_df_lst)

    #################################################
    # 2.4.5 PRED and 원달러 환율 종가 raw 생성
    #################################################       
    ###### 원달러 환율 종가 Raw
    tmp2 = raw1[['한국_BOK$731Y003$0000003$D']] #원/달러 종가
    tmp3 = raw4p[[col for col in raw4p.columns if '한국_BOK$731Y003$0000003$D' in col]]
    raw_true_total = pd.merge(tmp2, tmp3, left_index = True, right_index = True)
    raw_true_total.columns = [col.replace('한국_BOK$731Y003$0000003$D', 'TRUE') for col in raw_true_total.columns]

    ###### PRED Raw
    if df_PRED.shape[0] != 0:
        #raw_pred_total df
        df_date_pred = pd.DataFrame(pd.date_range(df_PRED.DATE.min(), empty_date), columns = ['DATE']).astype(str)
        #PRED는 5년 내내 존재하는 것이 아니라서 bfill 해서 가져오면 안 됨. ffill하는 로직만 추가함
        #20년도 초에는 threshold 생성 시 point 개수가 적어 reliability 떨어짐
        df_date_pred = df_date_pred.sort_values(by = 'DATE')
        df_date_pred = cvix_prep.biz(df_date_pred)

        raw_pred = pd.merge(df_date_pred, df_PRED, on = 'DATE', how = 'left')
        raw_pred = raw_pred.ffill()
        raw_pred = raw_pred.set_index('DATE') 

        raw_pred_pctchg = pd.DataFrame() 
        for idx, period in enumerate([1,10,20,40]):  #변화율 df 생성
            cal_pct = cvix_prep.get_pctchg_mean(raw_pred, period).bfill()
            cal_pct.columns = [x+pct_name_lst[idx] for x in cal_pct.columns]
            raw_pred_pctchg = pd.concat([raw_pred_pctchg, cal_pct], axis = 1)  
            
        raw_pred_total = pd.merge(raw_pred, raw_pred_pctchg, left_index = True, right_index = True)
    else:
        pass
        

    #################################################
    # 2.5 STEP 1. 변수별 레벨 산출
    #################################################          
    ##### Date Params
    ## harcoded
    date_tdy_ = pd.to_datetime(empty_date)
    d_date_end = (date_tdy_ - BDay(1)).strftime("%Y-%m-%d")
    d_date_start = (date_tdy_ - BDay(20)).strftime("%Y-%m-%d") # empty_date 기준 한 달 전 ~ 어제
    m_date_end = (date_tdy_ -BDay(20)).strftime("%Y-%m-%d")
    m_date_start = (date_tdy_ - BDay(40)).strftime("%Y-%m-%d") # empty_date 기준 두 달 전 ~ 한 달 전

    Month_df, Quater_df = cvix_prep.QM_serch_New(empty_date)
    Quater_df['Q_start'][0].strftime('%Y-%m-%d')

    end_th_date = Quater_df['Q_start'][0].strftime('%Y-%m-%d') #해당 분기의 1일 (str)
    end_th_date_ = Quater_df['Q_start'][0] #해당 분기의 1일 (datetime)

    st_th_date_ = end_th_date_ - pd.offsets.DateOffset(years = 5) #해당 분기 기준 5년 전 1일 (datetime)
    st_th_date = st_th_date_.strftime("%Y-%m-%d") #해당 분기 기준 5년 전 1일 (str)

    ##### raw dataframe 오늘 날짜만 가져오기 
    raw1_tdy = raw1[raw1.index == empty_date]
    raw2_tdy = raw2[raw2.index == empty_date]
    raw3_tdy = raw3[raw3.index == empty_date]
    raw4p_tdy = raw4p[raw4p.index == empty_date]
    raw_true_total_tdy = raw_true_total[raw_true_total.index == empty_date]
    

    ##### infinity 제거 후 보간 : infinity가 있을 경우 threshold가 빈 row로 나오게 됨
    raw1 = cvix_prep.remove_inf(raw1)
    raw2 = cvix_prep.remove_inf(raw2)
    raw3 = cvix_prep.remove_inf(raw3)
    raw4p = cvix_prep.remove_inf(raw4p)
    raw_true_total = cvix_prep.remove_inf(raw_true_total)  
    
    if df_PRED.shape[0] != 0:
        raw_pred_total_tdy = raw_pred_total[raw_pred_total.index == empty_date]
        raw_pred_total = cvix_prep.remove_inf(raw_pred_total)
    else: 
        raw_pred_total = None
        raw_pred_total_tdy = None
        pass    

    ##### raw_data 선택
    # raw_lst for threshold
    raw_lsta = [raw1, raw2, raw3, raw4p]
    raw_lstb = [raw_true_total]
    raw_lstc = [raw_pred_total]

    # raw_lst for VIX calculation (empty date 날짜의 데이터만 가져옴)
    raw_lsta_tdy = [raw1_tdy, raw2_tdy, raw3_tdy, raw4p_tdy]
    raw_lstb_tdy = [raw_true_total_tdy]
    raw_lstc_tdy = [raw_pred_total_tdy]

    #################################################
    # 2.5.1 단방향, 정방향 / 양방향 리스크 모음
    ################################################# 
    ##### col_lst_one_s
    # 단방향, 정방향 리스크 element 모음 - 높을수록 리스크 상승
    # CDS, VIX, 채권, 선현물 가격차(abs(선물 - 현물))
    s1 = [col for col in raw1.columns if meta_fnl[meta_fnl.VAR_NAME_new == col].CTGRY_v2.values.item() in (['CDS', 'VIX'])] #Finance
    s2 = [col for col in raw3.columns if ('VIX' in col)|('선현물가격차' in col)] #Derivative

    col_lst_one_s = s1 + s2

    ##### col_lst_two
    # 양방향 리스크 element 모음 - 너무 높거나 낮을수록 리스크 상승
    # 시장종합, 환율, 원/달러 예측
    t1 = raw2.columns.tolist() # Material
    t2 = [col for col in raw1.columns if meta_fnl[meta_fnl.VAR_NAME_new == col].CTGRY_v2.values.item() in (['시장종합','환율', '채권'])] #Finance
    t3 = raw4p.columns.tolist() #모든 변화율
    ta = [col for col in raw_true_total.columns] #원/달러 실제 데이터
    
    
    if df_PRED.shape[0] != 0:
        tb = [col for col in raw_pred_total.columns] #원/달러 예측 데이터
        col_lst_two = t1 + t2 + t3 + ta + tb
    else: 
        col_lst_two = t1 + t2 + t3 + ta
        pass     
    


    # col_lst_one_r
    # 단방향, 역방향 리스크 element 모음 - 낮을수록 리스크 상승
    # 장단기금리차 (10년물 채권 금리 - 2년물 채권 금리)
    col_lst_one_r = [col for col in raw3.columns if ('장단기금리차' in col)] #Derivative

    # threshold path check
    threshold_path = path_MODEL + '/ChemVIX_ABS/THRSHLD/'
    if not os.path.exists(threshold_path):
            os.makedirs(threshold_path)
            print(f'{threshold_path} created')
            
    # threshold list
    th_folder_lst = [th_folder for th_folder in os.listdir(path_MODEL + '/ChemVIX_ABS/THRSHLD/') if th_folder <= empty_date] 

    # empty date 기준 Chem VIX calculation (예측 USDKRW 제외)

    if ((end_th_date not in th_folder_lst)
        | (len(glob.glob(path_MODEL + '/ChemVIX_ABS/THRSHLD/' + end_th_date + '/*.csv')) == 0)) : # 해당 분기 threshold가 없을 경우 threshold 생성

        tmp_fnl = cvix_prep.buffer_gen(st_th_date, raw_lsta, yr = 5, a = 0.05, b = 0.05) 
        #TBD(TUNINGPT) : a는 버퍼의 크기, b는 버퍼의 길이를 나타내는 버퍼 결정 param                         
        tmp_OneTail, tmp_TwoTail = cvix_prep.threshold_gen(tmp_fnl, raw_lsta, col_lst_one_s, col_lst_one_r, col_lst_two)
        threshold_path = path_MODEL + f'/ChemVIX_ABS/THRSHLD/{end_th_date}/'

        if not os.path.exists(threshold_path):
            os.makedirs(threshold_path)

        tmp_OneTail.to_csv(threshold_path + 'Threshold_OneTail.csv', encoding = 'utf-8-sig')
        tmp_TwoTail.to_csv(threshold_path + 'Threshold_TwoTail.csv', encoding = 'utf-8-sig')                           
        print(f'Threshold Generation(v{end_th_date}) for True Vals Complete for empty date {empty_date}')

    else: #threshold가 있을 경우 데이터셋에서 읽어옴
        # 데이터셋 > 날짜 폴더가 비어있지 않도록 항상 정리해야 함 > 그렇지 않을 경우 에러 발생
        threshold_path = path_MODEL + f'/ChemVIX_ABS/THRSHLD/{end_th_date}/'
        tmp_OneTail = pd.read_csv(threshold_path + 'Threshold_OneTail.csv', index_col = 0)
        tmp_TwoTail = pd.read_csv(threshold_path + 'Threshold_TwoTail.csv', index_col = 0)

        print('No Threshold Generation')

    col_lst_one_s_new = [x for x in col_lst_one_s if x in tmp_OneTail.index.tolist()]
    col_lst_one_r_new = [x for x in col_lst_one_r if x in tmp_OneTail.index.tolist()]
    col_lst_two_new = [x for x in col_lst_two if x in tmp_TwoTail.index.tolist()]
    
    raw_tmp_ = cvix_prep.lv_gen(raw_lsta_tdy, tmp_OneTail, tmp_TwoTail, col_lst_one_s_new, col_lst_one_r_new, col_lst_two_new)
    print('Lv Generation for True Vals Complete')

    # empty date 기준 예측 USDKRW Chem VIX calculation
    # 예측 USDKRW의 threshold = 실제 USDKRW의 threshold
    # TBD(NEXTPHASE) : 예측값 로직 고도화 가능
    
    if df_PRED.shape[0] != 0:
        if ((end_th_date not in th_folder_lst)
            | (len(glob.glob(path_MODEL + '/ChemVIX_ABS/THRSHLD/' + end_th_date + '/*_Pred.csv')) == 0)) : # 해당 분기 threshold가 없을 경우 threshold 생성

            tmp_fnl_pred = cvix_prep.buffer_gen(st_th_date, raw_lstb, yr = 5, a = 0.05, b = 0.025)
            #TBD(TUNINGPT) : a는 버퍼의 크기, b는 버퍼의 길이를 나타내는 버퍼 결정 param
            fake, tmp_Pred = cvix_prep.threshold_gen(tmp_fnl_pred, raw_lstb, col_lst_one_s, col_lst_one_r, col_lst_two)
            tmp_Pred.index = [idx.replace('TRUE', 'PRED') for idx in tmp_Pred.index]
            threshold_path = path_MODEL + f'/ChemVIX_ABS/THRSHLD/{end_th_date}/'

            if not os.path.exists(threshold_path):
                try: os.makedirs(threshold_path)
                except: pass 

            tmp_Pred.to_csv(threshold_path + 'Threshold_Pred.csv', encoding = 'utf-8-sig')                           
            print(f'Threshold Generation(v{end_th_date}) for Pred Vals Complete for empty date {empty_date}')

        else:

            threshold_path = path_MODEL + f'/ChemVIX_ABS/THRSHLD/{end_th_date}/'
            tmp_Pred = pd.read_csv(threshold_path + 'Threshold_Pred.csv', index_col = 0)

            print('No Threshold Generation')
            
        raw_tmp_pred = cvix_prep.lv_gen(raw_lstc_tdy, pd.DataFrame(), tmp_Pred, col_lst_one_s, col_lst_one_r, col_lst_two)
        print('Lv Generation for Pred Vals Complete')
        
    else:
        raw_tmp_pred = None
        pass

    raw_tmp_all = pd.DataFrame()
    raw_tmp_all = pd.concat([raw_tmp_, raw_tmp_pred], axis = 1)

    # 생성되지 않은 Chem VIX가 있는지 확인
    if raw_tmp_all.isnull().sum().sum() == 0 : print('all levels generated')
    else : print('not all levels generated, there exist null lv categories')

    # 변수별 레벨 완성
    raw_tmp_all.to_csv(ChemVIX_path_lv + '/LV_of_the_DAY.csv', encoding = 'utf-8-sig')

    # USDKRW 원/달러 종가 리스크 지수 산출
    usdkrw_col = [col for col in raw_tmp_all.columns if '한국_BOK$731Y003$0000003$D' in col] #원/달러 종가
    df_usdkrw = raw_tmp_all[usdkrw_col]
    df_usdkrw.columns = [col.replace('한국_BOK$731Y003$0000003$D', 'USDKRW') for col in df_usdkrw.columns]

    p1 = df_usdkrw['USDKRW_WoW변화율']
    p2 = df_usdkrw['USDKRW_MoM변화율']
    p3 = df_usdkrw['USDKRW_2MoM변화율']
    
    ## hardcoded
    df_usdkrw['USDKRW_장기변화율'] = 0.4*p1 + 0.3*p2 + 0.3*p3 
    
    ## 원/달러 예측 스코어는 일별 변화율과 장기 변화율 두 가지 가중치가 있음
    usdkrw_cv_score = cvix_prep.double_wgt(df_usdkrw['USDKRW'].item(), df_usdkrw['USDKRW_변화율'].item(), df_usdkrw['USDKRW_장기변화율'].item(), thlda = 5, thldb = 6)*100/15
    df_summary_ytdy_ = dbh.select_data('DAILY_SUMM', destination, 'VIEW_DATE', DATE_START = d_date_start, DATE_END = d_date_end)
    #한 달 전 ~ 전일까지의 원/달러 Chem VIX 들고옴

    if len(df_summary_ytdy_) != 0 :
        df_summary_ytdy_v2 = cvix_prep.gen_update_dt_max(df_summary_ytdy_, ['VIEW_DATE'])
        usdkrw_cv_score_ytdy = df_summary_ytdy_v2[df_summary_ytdy_v2.VIEW_DATE == df_summary_ytdy_v2.VIEW_DATE.max()]['USDKRW_CV_SCORE'].item()
        # 그 중 가장 전일에 가까운 원/달러 Chem VIX를 전일 Chem VIX라 정의함
        cv_dod = usdkrw_cv_score - usdkrw_cv_score_ytdy #오늘 Chem VIX - 전일 Chem VIX로 DOD 산출
    else: cv_dod = 99999.99999

    # update data TBD
    # 모델 + Chem VIX 총 Summary df인 DAILY SUMM에 업데이트
    # dbh.update_data('DAILY_SUMM', destination, {'USDKRW_CV_SCORE' : usdkrw_cv_score, 'CV_DOD': cv_dod}, {'VIEW_DATE' : empty_date}, '')

    # STEP 2. 변수별 레벨 > 단순 변수별 가중 적용 > 가중 로직 적용 전 구분별 레벨 만드는 과정
    # 구분 내 변수 가중
    # TBD(TUNINGPT) : 구분 내 변수 가중 조정 가능 (META 내 가중(POWER 컬럼)을 수정해야함)
    power_1_lst = meta_fnl[meta_fnl.MATRIX_TYPE == 1].VAR_NAME_new.tolist() #Finance (113개 변수)
    power_2_lst = meta_fnl[meta_fnl.MATRIX_TYPE == 2].VAR_NAME.tolist() #Material (65개 변수)
    power_3_lst = meta_fnl[meta_fnl.MATRIX_TYPE == 3].VAR_NAME.tolist() #예측 (1개 변수)

    
    raw_tmp_all = abs(raw_tmp_all)
    raw_lv_ = raw_tmp_all.copy()

    check1 = []
    check2 = []
    check3 = []
    repls = ('_변화율', ''), ('_WoW변화율',''), ('_MoM변화율', ''), ('_2MoM변화율', ''), ('_선현물가격차', ''), ('_장단기금리차', '')

    for e in raw_tmp_all.columns:
        h = reduce(lambda a, kv: a.replace(*kv), repls, e)
        if h in power_1_lst: 
            pwr = meta_fnl[meta_fnl.VAR_NAME_new == h].POWER.item()
            check1.append(e)
        elif h in power_2_lst: 
            pwr = meta_fnl[meta_fnl.VAR_NAME == h].POWER.item()
            check2.append(e)
        else: 
            pwr = 1
            check3.append(e)
        raw_lv_[e] = raw_tmp_all[e]*pwr

    print("no of finance variables: " + str(len(check1))) #565
    print("no of material variables: " + str(len(check2))) #65
    print("no of variables w/o power: " + str(len(check3))) #27

    # 단순 변수별 가중 적용을 위한 변수 이름 변경
    raw_lv_v2 = raw_lv_.copy()
    repls = ('_변화율', ''), ('_WoW변화율',''), ('_MoM변화율', ''), ('_2MoM변화율', ''), ('_선현물가격차', ''), ('_장단기금리차', '')

    chg1 = []
    chg2 = []
    chg3 = []

    for col in raw_lv_.columns: 
        col_ = reduce(lambda a, kv: a.replace(*kv), repls, col)

        if col_ in power_1_lst + power_2_lst + power_3_lst :
            if (col_ in power_1_lst) : 
                col_new_pre = meta_fnl[meta_fnl.VAR_NAME_new == col_].CTGRY.item() + '_' + meta_fnl[meta_fnl.VAR_NAME_new == col_].CTGRY_v2.item()
                chg1.append(col_)
            else:
                col_new_pre = meta_fnl[meta_fnl.VAR_NAME == col_].CTGRY.item() + '_' + meta_fnl[meta_fnl.VAR_NAME == col_].CTGRY_v2.item()
                chg2.append(col_)

            if '_변화율' in col : col_new = col_new_pre + '_변화율'
            elif '_WoW변화율' in col : col_new = col_new_pre + '_WoW변화율'
            elif '_2MoM변화율' in col : col_new = col_new_pre + '_2MoM변화율'
            elif '_MoM변화율' in col : col_new = col_new_pre + '_MoM변화율'
            else : col_new = col_new_pre

            raw_lv_v2 = raw_lv_v2.rename(columns = {col:col_new})         

        else : chg3.append(col)

    # 단순 변수별 가중 적용을 위한 가중 평균 산출
    col_lst = raw_lv_v2.columns.unique().tolist() #203
    raw_lv_v2_mean = pd.DataFrame(index = raw_lv_v2.index, columns = col_lst)

    for col in col_lst:
        if raw_lv_v2.columns.tolist().count(col) == 1: 
            raw_lv_v2_mean[col] = raw_lv_v2[col]

        else: 
            raw_lv_v2_mean[col] = raw_lv_v2[col].sum(axis = 1)


    # 장기 변화율 레벨 산정 for finance
    cntry_lst = meta_fnl[meta_fnl.MATRIX_TYPE == 1].CTGRY.unique().tolist()

    for e in cntry_lst:
        for a in ['시장종합', '환율']:
            w1 = raw_lv_v2_mean[e + '_' + a + '_WoW변화율']
            w2 = raw_lv_v2_mean[e + '_' + a + '_MoM변화율']
            w3 = raw_lv_v2_mean[e + '_' + a + '_2MoM변화율']
            ## hardcoded
            raw_lv_v2_mean[e + '_' + a + '_장기변화율'] = 0.4*w1 + 0.3*w2 + 0.3*w3  

    # 장기 변화율 레벨 산정 for pred
    if df_PRED.shape[0] != 0:
        p1 = raw_lv_v2_mean['예측_USDKRW(예측)_WoW변화율']
        p2 = raw_lv_v2_mean['예측_USDKRW(예측)_MoM변화율']
        p3 = raw_lv_v2_mean['예측_USDKRW(예측)_2MoM변화율']
        ## hardcoded
        raw_lv_v2_mean['예측_USDKRW(예측)_장기변화율'] = 0.4*p1 + 0.3*p2 + 0.3*p3
    else:
        pass
        

    # Natural Gas 선현물 가격차 0 하드코딩 (Natural Gas는 현물가 데이터가 없어 선현물 가격차를 산출할 수 없음)
    raw_lv_v2_mean['에너지_Natural Gas_선현물가격차'] = 0


    # 가중 로직 적용 전 구분별 레벨 완성
    raw_lv_v2_mean_ = raw_lv_v2_mean.copy()
    raw_lv_v2_mean_.to_csv(ChemVIX_path_lv + '/LV_of_the_DAY_WGTD.csv', encoding = 'utf-8-sig')

    # STEP A. ChemVIX_Score_Matrix 생성
    # tb_chvs_l2_cv_score_matrix_h (일별 스코어 Matrix 테이블) col 생성
    raw_all_lst = raw_lv_v2_mean_.columns.tolist()
    raw_org_lst = [col for col in raw_lv_v2_mean_.columns.tolist() if ('변화율' not in col) & ('장단기금리차' not in col) & ('선현물가격차' not in col)]
    raw_wgt_lst = list(set(raw_all_lst).difference(set(raw_org_lst)))

    # tb_chvs_l2_cv_score_matrix_h (일별 스코어 Matrix 테이블) df 생성
    cv_score_matrix_col_lst = ['VIEW_DATE', 'MATRIX_TYPE', 'MATRIX_NAME', 'CATEGORY_TYPE', 'CATEGORY_NAME', 'SUBCATEGORY_TYPE', 'SUBCATEGORY_NAME', 'ORG_LV', 'ORG_SCORE', 'BASE_WGT_LV', 'EXTRA_WGT_LV', 'WGT_SCORE', 'FINAL_LV',  'FINAL_SCORE', 'ABS_YN']
    df_score_matrix1 = pd.DataFrame(columns = cv_score_matrix_col_lst)
    lst = []

    for item in raw_org_lst:

        tmp = pd.DataFrame(index = [0], columns = cv_score_matrix_col_lst)
        ctgry_nm = item.split('_')[0]    
        subctgry_nm = item.split('_')[1]   

        tmp['VIEW_DATE'] = empty_date

        tmp['MATRIX_NAME'] = meta_fnl[meta_fnl.CTGRY == ctgry_nm].MATRIX.unique().item()
        tmp['MATRIX_TYPE'] = meta_fnl[meta_fnl.CTGRY == ctgry_nm].MATRIX_TYPE.unique().item()

        tmp['CATEGORY_NAME'] = ctgry_nm
        tmp['CATEGORY_TYPE'] = meta_fnl[meta_fnl.CTGRY == ctgry_nm].CTGRY_TYPE.unique().item()

        tmp['SUBCATEGORY_NAME'] = subctgry_nm
        tmp['SUBCATEGORY_TYPE'] = meta_fnl[meta_fnl.CTGRY_v2 == subctgry_nm].CTGRY_v2_TYPE.unique().item()

        col_nm = ctgry_nm + '_' + subctgry_nm
        tmp['ORG_LV'] = raw_lv_v2_mean_.loc[empty_date, col_nm]

        if (subctgry_nm == '시장종합')|(subctgry_nm == '환율')|(subctgry_nm == 'USDKRW(예측)'): #Finance 시장종합, 환율, USDKRW는 변화율과 장기변화율 두 가지 가중 적용
            tmp['BASE_WGT_LV'] = raw_lv_v2_mean_.loc[empty_date, col_nm + '_변화율'] #예. 6
            tmp['EXTRA_WGT_LV'] = raw_lv_v2_mean_.loc[empty_date, col_nm + '_장기변화율'] #예. 8
            tmp['FINAL_LV'] = cvix_prep.double_wgt(tmp['ORG_LV'].item(), tmp['BASE_WGT_LV'].item(), tmp['EXTRA_WGT_LV'].item(), thlda = 0, thldb = 0)
            # 기존레벨 = 7, BASE_WGT_LV = 6, EXTRA_WGT_LV = 8인 경우, BASE_WGT_LV은 thlda인 5 초과, EXTRA_WGT_LV은 thldb인 6초과를 만족하므로 가중로직 적용:
            # FINAL_LV = 7 + 6/4 + 8/4

            # 기존레벨 = 7, BASE_WGT_LV = 6, EXTRA_WGT_LV = 3인 경우, BASE_WGT_LV은 thlda인 5 초과, EXTRA_WGT_LV은 thldb인 6초과를 만족하므로 가중로직 적용:
            # FINAL_LV = 7 + 6/4 + 0/4

            # TBD(TUNINGPT) : 가중치가 얼마 이상일 때 가중을 적용하는지 결정하는 param (thlda, thldb) 조정 가능

        elif (subctgry_nm == 'CDS')|(subctgry_nm == 'VIX'): #Finance CDS, VIX 변화율 한 가지 가중 적용
            tmp['BASE_WGT_LV'] = raw_lv_v2_mean_.loc[empty_date, col_nm + '_변화율']   
            tmp['FINAL_LV'] = cvix_prep.single_wgt(tmp['ORG_LV'].item(), tmp['BASE_WGT_LV'].item(), thld = 0)
            # 기존레벨 = 7, BASE_WGT_LV = 6인 경우, BASE_WGT_LV 5 초과를 만족하므로 가중로직 적용:
            # FINAL_LV = 7 + 6/2
            # TBD(TUNINGPT) : 가중치가 얼마 이상일 때 가중을 적용하는지 결정하는 param (thld) 조정 가능

        elif (subctgry_nm == '채권'): #Finance 채권 장단기 금리차 한 가지 가중 적용
            tmp['BASE_WGT_LV'] = raw_lv_v2_mean_.loc[empty_date, col_nm + '_장단기금리차']
            tmp['FINAL_LV'] = cvix_prep.single_wgt(tmp['ORG_LV'].item(), tmp['BASE_WGT_LV'].item(), thld = 0)
            #TBD(TUNINGPT) : 가중치가 얼마 이상일 때 가중을 적용하는지 결정하는 param (thld) 조정 가능

        else: #Material 선현물 가격차 한 가지 가중 적용
            tmp['BASE_WGT_LV'] = raw_lv_v2_mean_.loc[empty_date, col_nm + '_선현물가격차']
            tmp['FINAL_LV'] = cvix_prep.single_wgt(tmp['ORG_LV'].item(), tmp['BASE_WGT_LV'].item(), thld = 0)
            #TBD(TUNINGPT) : 가중치가 얼마 이상일 때 가중을 적용하는지 결정하는 param (thld) 조정 가능

        df_score_matrix1 = pd.concat([df_score_matrix1, tmp])
    # 아예 다른 방식 (예. 정규화..그러나 정규화 적용 시 튀는 레벨을 줄여주어서 오히려 인사이트가 좋지 않았음)을 적용할지 조정 가능

    df_score_matrix1['ORG_SCORE'] = df_score_matrix1['ORG_LV']*100/15
    df_score_matrix1['FINAL_SCORE'] = df_score_matrix1['FINAL_LV']*100/15
    df_score_matrix1['WGT_SCORE'] = abs(df_score_matrix1['FINAL_SCORE'] - df_score_matrix1['ORG_SCORE'])
    df_score_matrix1['ABS_YN'] = 2 # 23.04.18 Version Gubun
    df_score_matrix1 = df_score_matrix1.sort_values(by = ['MATRIX_TYPE', 'CATEGORY_TYPE', 'SUBCATEGORY_TYPE'])

    df_score_matrix_ = df_score_matrix1.copy()
    df_score_matrix_.index = range(len(df_score_matrix_))

    df_score_matrix_[['MATRIX_TYPE', 'CATEGORY_TYPE', 'SUBCATEGORY_TYPE', 'ABS_YN']] = df_score_matrix_[['MATRIX_TYPE', 'CATEGORY_TYPE', 'SUBCATEGORY_TYPE', 'ABS_YN']].astype(int) #Change! int
    df_score_matrix_[['ORG_LV', 'BASE_WGT_LV', 'EXTRA_WGT_LV', 'FINAL_LV', 'ORG_SCORE', 'WGT_SCORE', 'FINAL_SCORE']] = df_score_matrix_[['ORG_LV', 'BASE_WGT_LV', 'EXTRA_WGT_LV', 'FINAL_LV', 'ORG_SCORE', 'WGT_SCORE', 'FINAL_SCORE']].astype(float)
    
    ## 인도 CDS 제외 로직 추가(240801)
    df_score_matrix_.loc[(df_score_matrix_['CATEGORY_NAME']=='인도')&(df_score_matrix_['SUBCATEGORY_NAME']=='CDS'), ['FINAL_LV', 'FINAL_SCORE']] = [np.nan] * 2 
    
    df_score_matrix_.to_csv(ChemVIX_path_matrix + '/ChemVIX_Score_Matrix.csv', encoding = 'utf-8-sig')
    dbh.save_data(df_score_matrix_, 'CV_SCORE_MAT_ABS', destination)
    
    print(f'no of rows in df_score_matrix: {len(df_score_matrix_)}')
    print('chemvix score matrix generation complete')

    # CV_WEIGHT_MAT에서 구분별 가중치 읽어오기
    df_weight_matrix = dbh.select_data('CV_WEIGHT_MAT', dest = destination, between_field_nm='', USER_NAME = '금융기획팀')
    #TBD(TUNINGPT) : 22년 1Q에는 금융기획팀만 사용 예정이므로 USER NAME 금융기획팀 하드코딩 > 추후 Chem VIX 사용 부서 확대 시 수정 필요
    df_weight_matrix_max = cvix_prep.gen_update_dt_max(df_weight_matrix, ['USER_TYPE', 'MATRIX_TYPE', 'CATEGORY_TYPE', 'SUBCATEGORY_TYPE'])

    print(f'no of rows in df_weight_matrix: {len(df_weight_matrix_max)}')
    print('chemvix weight matrix loaded')

    # STEP B. ChemVIX_Total_Score_Matrix 생성
    # tb_chvs_l2_cv_total_score_matrix_h(대구분별 스코어 matrix) col 생성
    total_score_matrix_col_lst = ['VIEW_DATE', 'MATRIX_TYPE', 'MATRIX_NAME', 'CATEGORY_TYPE', 'CATEGORY_NAME', 'FINAL_LV', 'FINAL_SCORE']
    tmp_col_lst = ['VIEW_DATE', 'MATRIX_TYPE', 'MATRIX_NAME', 'CATEGORY_TYPE', 'CATEGORY_NAME']

    tmp = df_score_matrix_.copy()[tmp_col_lst].drop_duplicates().reset_index(drop = True)
    df_total_score_matrix = pd.DataFrame(index = range(len(tmp)), columns = total_score_matrix_col_lst).reset_index(drop = True)
    df_total_score_matrix[tmp_col_lst] = tmp[tmp_col_lst]

    # tb_chvs_l2_cv_total_score_matrix_h(대구분별 스코어 matrix) df 생성
    for ctgry_nm in df_total_score_matrix.CATEGORY_NAME:

        tmp_weight = df_weight_matrix_max[df_weight_matrix_max.CATEGORY_NAME == ctgry_nm]
        tmp_lv = df_score_matrix_[df_score_matrix_.CATEGORY_NAME == ctgry_nm]

        subctgry_list = tmp_weight.SUBCATEGORY_TYPE.unique().tolist()
        denom = tmp_weight.WGT_VAL.sum()

        fnl_lv = 0

        for subctgry_typ in subctgry_list:
            frac = tmp_weight[tmp_weight.SUBCATEGORY_TYPE == subctgry_typ].WGT_VAL.item()/denom
            lv = tmp_lv[tmp_lv.SUBCATEGORY_TYPE == subctgry_typ].FINAL_LV.item()
            lv_pre = frac * lv

            fnl_lv = fnl_lv + lv_pre

        idx = df_total_score_matrix[df_total_score_matrix.CATEGORY_NAME == ctgry_nm].index.item()
        df_total_score_matrix.loc[idx, 'FINAL_LV'] = fnl_lv

    df_total_score_matrix['FINAL_SCORE'] = df_total_score_matrix['FINAL_LV']*100/15
    df_total_score_matrix[['VIEW_DATE', 'MATRIX_NAME', 'CATEGORY_NAME']] = df_total_score_matrix[['VIEW_DATE', 'MATRIX_NAME', 'CATEGORY_NAME']].astype(str)
    df_total_score_matrix[['MATRIX_TYPE', 'CATEGORY_TYPE']] = df_total_score_matrix[['MATRIX_TYPE', 'CATEGORY_TYPE']].astype(int)
    df_total_score_matrix[['FINAL_LV', 'FINAL_SCORE']] = df_total_score_matrix[['FINAL_LV', 'FINAL_SCORE']].astype(float)
    
    

    ###############################################################################################################
    # 3 Month Mean Cal
    ###############################################################################################################
    Bf3m_start = (pd.to_datetime(empty_date) - relativedelta(months = 3)).replace(day = 1) - BDay(1)  ## 2024-06-04  + BDay(0) -> -BDay(1) 로 변경
    Bf3m_end = pd.to_datetime(empty_date).replace(day = 1) - BDay(1)

    df_tot_score_mat = dbh.select_data('CV_TOTAL_SCORE_MAT_ABS', destination, 'VIEW_DATE', DATE_START = Bf3m_start, DATE_END = Bf3m_end)
   
    if len(df_tot_score_mat) != 0 :
        df_tot_score_mat = df_tot_score_mat.drop('M3_MOM_SCORE_MEAN', axis =1 )
        df_tot_score_mat = df_tot_score_mat.sort_values(['MATRIX_NAME', 'CATEGORY_NAME', 'VIEW_DATE', 'UPDATE_DATE'])
        df_tot_score_mat = df_tot_score_mat.drop_duplicates(['MATRIX_NAME', 'CATEGORY_NAME', 'VIEW_DATE'], keep = 'last').reset_index(drop=True)        

        Bf3m_mean_df = df_tot_score_mat.groupby(['MATRIX_NAME', 'CATEGORY_NAME'])['FINAL_SCORE'].mean()
        Bf3m_mean_df = pd.DataFrame(Bf3m_mean_df).reset_index().rename(columns = {'FINAL_SCORE' : 'M3_MOM_SCORE_MEAN'})
        df_total_score_matrix = pd.merge(df_total_score_matrix, Bf3m_mean_df
                                         , how = 'left'
                                         , left_on = ['MATRIX_NAME', 'CATEGORY_NAME']
                                         , right_on =['MATRIX_NAME', 'CATEGORY_NAME'])
    else:
        df_total_score_matrix['M3_MOM_SCORE_MEAN'] = 30.0
        print('M3_MOM_SCORE_MEAN not calculated')
        dlp.logger.info('M3_MOM_SCORE_MEAN not calculated')


    df_total_score_matrix = df_total_score_matrix[['VIEW_DATE', 'MATRIX_TYPE', 'MATRIX_NAME', 'CATEGORY_TYPE'
                                                   , 'CATEGORY_NAME', 'FINAL_LV', 'FINAL_SCORE', 'M3_MOM_SCORE_MEAN']]
    

    df_total_score_matrix.to_csv(ChemVIX_path_matrix + '/ChemVIX_Total_Score_Matrix.csv', encoding = 'utf-8-sig')
    dbh.save_data(df_total_score_matrix, 'CV_TOTAL_SCORE_MAT_ABS', dest = destination, cnt = 20)

    print(f'no of rows in df_total_score_matrix: {len(df_total_score_matrix)}')
    print('chemvix total score matrix generation complete')

    # STEP C. ChemVIX_Summary_Matrix 생성
    #tb_chvs_l2_cv_summary_matrix_h(ChemVIX 일별 summary matrix) col 생성
    summary_col_lst = ['VIEW_DATE', 'TOTAL_SCORE', 'TOTAL_LV', 'FINANCE_SCORE', 'FINANCE_LV', 'MATERIAL_SCORE', 'MATERIAL_LV', 'PRED_SCORE', 'PRED_LV', 'TOTAL_DOD', 'TOTAL_MOM', 'FINANCE_DOD', 'MATERIAL_DOD']
    df_summary = pd.DataFrame(index = [0], columns = summary_col_lst).reset_index(drop = True)
    # tb_chvs_l2_cv_summary_matrix_h(ChemVIX 일별 summary matrix) df 생성
    # Finance, Material, 예측 lv
    for matrix_nm in df_total_score_matrix.MATRIX_NAME.unique().tolist():

        tmp_weight_v2 = df_weight_matrix_max[df_weight_matrix_max.MATRIX_NAME == matrix_nm]
        tmp_lv_v2 = df_total_score_matrix[df_total_score_matrix.MATRIX_NAME == matrix_nm]

        ctgry_lst = tmp_lv_v2.CATEGORY_TYPE.unique().tolist()
        denom_v2 = tmp_weight_v2.WGT_VAL.sum()

        fnl_lv_v2 = 0
        for ctgry_typ in ctgry_lst:
            frac_v2 = tmp_weight_v2[tmp_weight_v2.CATEGORY_TYPE == ctgry_typ].WGT_VAL.sum()/denom_v2
            lv_v2 = tmp_lv_v2[tmp_lv_v2.CATEGORY_TYPE == ctgry_typ].FINAL_LV.item()
            lv_pre_v2 = frac_v2 * lv_v2   
            fnl_lv_v2 = fnl_lv_v2 + lv_pre_v2

        locals() [matrix_nm + '_total_lv'] = fnl_lv_v2  

    # Total lv
    
    denom_v3 = df_weight_matrix_max.WGT_VAL.sum()
    ALL_TOTAL_lv = 0
    
    if df_PRED.shape[0] != 0:
        matrix_lst = ['FINANCE', 'MATERIAL', '예측']
        for matrix_nm in matrix_lst:
            frac_v3 = df_weight_matrix_max[df_weight_matrix_max.MATRIX_NAME == matrix_nm].WGT_VAL.sum()/denom_v3
            lv_v3 = locals() [matrix_nm + '_total_lv']
            lv_pre_v3 = frac_v3 * lv_v3
            ALL_TOTAL_lv = ALL_TOTAL_lv + lv_pre_v3
    else:
        matrix_lst = ['FINANCE', 'MATERIAL']
        denom_v3 = 0.8 # 1 - 0.2(예측 가중치)
        for matrix_nm in matrix_lst:
            frac_v3 = df_weight_matrix_max[df_weight_matrix_max.MATRIX_NAME == matrix_nm].WGT_VAL.sum()/denom_v3
            lv_v3 = locals() [matrix_nm + '_total_lv']
            lv_pre_v3 = frac_v3 * lv_v3
            ALL_TOTAL_lv = ALL_TOTAL_lv + lv_pre_v3

    ###############################################################################################################
    # DoD / MoM / 백분위 계산
    ###############################################################################################################
    df_summary.loc[0, 'VIEW_DATE'] = empty_date
    df_summary.loc[0, 'FINANCE_LV'] = FINANCE_total_lv
    df_summary.loc[0, 'MATERIAL_LV'] = MATERIAL_total_lv
    df_summary.loc[0, 'TOTAL_LV'] = ALL_TOTAL_lv

    df_summary.loc[0, 'FINANCE_SCORE'] = FINANCE_total_lv*100/15 #FINANCE SCORE는 여러 지표가 합쳐져 숫자가 너무 작음 : 15대신 12로 나눔
    df_summary.loc[0, 'MATERIAL_SCORE'] = MATERIAL_total_lv*100/15
    df_summary.loc[0, 'TOTAL_SCORE'] = ALL_TOTAL_lv*100/15 #ALL SCORE는 여러 지표가 합쳐져 숫자가 너무 작음 : 15대신 12로 나눔
    
    if df_PRED.shape[0] != 0:
        df_summary.loc[0, 'PRED_LV'] = 예측_total_lv #TBD
        df_summary.loc[0, 'PRED_SCORE'] = 예측_total_lv*100/15     
        
    else :
        예측_total_lv = np.nan
        df_summary.loc[0, 'PRED_LV'] = 예측_total_lv
        df_summary.loc[0, 'PRED_SCORE'] = 예측_total_lv*100/15
        

        
    ###############################################################################################################
    # 1) Quantile
    ###############################################################################################################            
    
    # past_data import
    ## st_th_date : 해당 분기 기준 5년 전 1일 (str) --> Threshold 계산과 같음
    df_summary_qut = dbh.select_data('CV_DAILY_SUMM_ABS', destination, 'VIEW_DATE', DATE_START = st_th_date, DATE_END = yesterday)

    if len(df_summary_qut) != 0 :
        # Get Quantile
        df_summary_qut = df_summary_qut.sort_values(['VIEW_DATE', 'UPDATE_DATE'])
        df_summary_qut = df_summary_qut.drop_duplicates(['VIEW_DATE'], keep = 'last').reset_index(drop=True)
        df_summary_qut = df_summary_qut.drop(['VIEW_ID','UPDATE_DATE'], axis =1)
        df_summary_qut = df_summary_qut[df_summary.columns]
        df_summary_qut = df_summary_qut.append(df_summary)

        for col in df_summary_qut.columns:
            if 'SCORE' in col:
                if 'PRED_SCORE' in col:
                    df_summary_pred = df_summary_qut[~df_summary_qut['PRED_LV'].isna()].copy()
                    if len(df_summary_pred) > 1:
                        Quantile_rslt = cvix_prep.get_Zscore_quantile(np.array(df_summary_pred[col]))[3]
                        zero_pad = np.zeros(df_summary_qut.shape[0] -len(Quantile_rslt))
                        Quantile_rslt = np.append(zero_pad,Quantile_rslt)
                    else:
                        Quantile_rslt = np.zeros(df_summary_qut.shape[0])
                else:
                    Quantile_rslt = cvix_prep.get_Zscore_quantile(np.array(df_summary_qut[col]))[3]
                    
                df_summary_qut[col +'_QUAT'] = [round(100 - x, 1) for x in Quantile_rslt]
                df_summary_fnl = df_summary_qut[df_summary_qut['VIEW_DATE'] == empty_date].reset_index(drop=True)
            else: 
                pass
    else: 
        for col in df_summary.columns:
            if 'SCORE' in col:
                df_summary[col +'_QUAT'] = 100
                df_summary_fnl = df_summary.copy()

        print('Quantile not calculated')
        dlp.logger.info('Quantile not calculated') 
                
    
    
    ###############################################################################################################
    # 2) DoD
    ###############################################################################################################
    df_summary_ytdy = dbh.select_data('CV_DAILY_SUMM_ABS', destination, 'VIEW_DATE', DATE_START = d_date_start, DATE_END = d_date_end)
    if len(df_summary_ytdy) != 0 :
        df_summary_ytdy = df_summary_ytdy.sort_values(['VIEW_DATE', 'UPDATE_DATE'])
        df_summary_ytdy = df_summary_ytdy.drop_duplicates('VIEW_DATE', keep = 'last').reset_index(drop=True)        
        df_summary_ytdy = cvix_prep.gen_update_dt_max(df_summary_ytdy, ['VIEW_DATE'])
        df_summary_ytdy_max = df_summary_ytdy[df_summary_ytdy.VIEW_DATE == df_summary_ytdy.VIEW_DATE.max()]
        
        df_summary_fnl.loc[0, 'TOTAL_DOD'] = round((ALL_TOTAL_lv*100/15) - df_summary_ytdy_max['TOTAL_SCORE'].item(), 1)
        df_summary_fnl.loc[0, 'FINANCE_DOD'] = round((FINANCE_total_lv*100/15) - df_summary_ytdy_max['FINANCE_SCORE'].item(), 1)
        df_summary_fnl.loc[0, 'MATERIAL_DOD'] = round((MATERIAL_total_lv*100/15) - df_summary_ytdy_max['MATERIAL_SCORE'].item(), 1)
        df_summary_fnl.loc[0, 'TOTAL_QUAT_DOD'] = round((df_summary_fnl['TOTAL_SCORE_QUAT'].item() - df_summary_ytdy_max['TOTAL_SCORE'].item()),1)
        df_summary_fnl.loc[0, 'PRED_DOD'] = round((예측_total_lv*100/15) - df_summary_ytdy_max['PRED_SCORE'].item() ,1)
    else:
        df_summary_fnl.loc[0, 'TOTAL_DOD'] = 99999.99999
        df_summary_fnl.loc[0, 'FINANCE_DOD'] = 99999.99999
        df_summary_fnl.loc[0, 'MATERIAL_DOD'] = 99999.99999
        df_summary_fnl.loc[0, 'PRED_DOD'] = 99999.99999
        df_summary_fnl.loc[0, 'TOTAL_QUAT_DOD'] = 99999.99999

        print('dod not calculated')
        dlp.logger.info('dod not calculated')


    ###############################################################################################################
    # 3) MoM
    ###############################################################################################################    
    
    df_summary_mth = dbh.select_data('CV_DAILY_SUMM_ABS', destination, 'VIEW_DATE', DATE_START = m_date_start, DATE_END = m_date_end)

    if len(df_summary_mth) != 0 :           
        df_summary_mth = df_summary_mth.sort_values(['VIEW_DATE'])
        df_summary_mth = cvix_prep.gen_update_dt_max(df_summary_mth, ['VIEW_DATE'])
        df_summary_mth_max = df_summary_mth[df_summary_mth.VIEW_DATE == df_summary_mth.VIEW_DATE.max()]
        df_summary_fnl.loc[0, 'TOTAL_MOM'] = round((ALL_TOTAL_lv*100/15) - df_summary_mth_max['TOTAL_SCORE'].item(), 1)
        df_summary_fnl.loc[0, 'TOTAL_QUAT_MOM'] = round((df_summary_fnl['TOTAL_SCORE_QUAT'].item() - df_summary_mth_max['TOTAL_SCORE'].item()),1)
    else: 
        df_summary_fnl.loc[0, 'TOTAL_MOM'] = 99999.99999
        df_summary_fnl.loc[0, 'TOTAL_QUAT_MOM'] = 99999.99999
        
        print('mom not calculated')
        dlp.logger.info('mom not calculated')
        
  
    
    # today rslt 
    df_summary_fnl['VIEW_DATE'] = df_summary_fnl['VIEW_DATE'].astype(str)
    float_col_lst = ['TOTAL_SCORE', 'TOTAL_LV', 'FINANCE_SCORE', 'FINANCE_LV', 'MATERIAL_SCORE', 'MATERIAL_LV', 'PRED_SCORE', 'PRED_LV'
                     , 'TOTAL_DOD', 'TOTAL_MOM', 'FINANCE_DOD', 'MATERIAL_DOD', 'PRED_DOD'
                     , 'TOTAL_SCORE_QUAT', 'FINANCE_SCORE_QUAT', 'MATERIAL_SCORE_QUAT', 'PRED_SCORE_QUAT'
                     , 'TOTAL_QUAT_DOD', 'TOTAL_QUAT_MOM']
    
    df_summary_fnl[float_col_lst] = df_summary_fnl[float_col_lst].astype(float)            
    
    # column sorting
    df_summary_fnl = df_summary_fnl[['VIEW_DATE', 'TOTAL_SCORE', 'TOTAL_LV', 'FINANCE_SCORE',
                                     'FINANCE_LV', 'MATERIAL_SCORE', 'MATERIAL_LV', 'PRED_SCORE', 'PRED_LV',
                                     'TOTAL_DOD', 'TOTAL_MOM', 'TOTAL_QUAT_DOD', 'TOTAL_QUAT_MOM',
                                     'FINANCE_DOD', 'MATERIAL_DOD', 'PRED_DOD', 'TOTAL_SCORE_QUAT',
                                     'FINANCE_SCORE_QUAT', 'MATERIAL_SCORE_QUAT', 'PRED_SCORE_QUAT']
                                   ]    
   
    dbh.save_data(df_summary_fnl, 'CV_DAILY_SUMM_ABS', dest = destination, cnt = 20) # 운영계
    df_summary_fnl.to_csv(ChemVIX_path_matrix + '/ChemVIX_Summary_Matrix.csv', encoding = 'utf-8-sig')
    
    print(f'no of rows in df_summary: {len(df_summary_fnl)}')
    print('chemvix daily summary matrix generation complete')
    print(f'chemvix code complete for {empty_date}')

    dlp.logger.info(f'no of rows in df_summary: {len(df_summary_fnl)}')
    dlp.logger.info('chemvix daily summary matrix generation complete')
    dlp.logger.info(f'chemvix code complete for {empty_date}')
