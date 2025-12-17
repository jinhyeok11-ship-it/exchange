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
"""
#######################################################
#                    1.  라이브러리 Import             #
#######################################################
"""

import dlp
import pandas as pd
import DBHelper_AC as dbh
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
import numexpr as ne
from tqdm import tqdm
from glob import glob
import ac_preprocess_util as prep
from scipy.stats import shapiro
from scipy.stats import anderson
from Var_func import calculate, rule, corr_df_calc, anomy_replace, estimate, sampling, sampling_2, assess_model
import numpy as np
from datetime import datetime
import multiprocessing
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
import os
import sys
from pandas.tseries.offsets import BDay


"""
#######################################################
#               2.  사용자 정의 함수                    #
#######################################################
"""

"""
############################
  2.1)  메타 데이터 전처리
############################
"""
def prep_tmp_vmt(tmp_vmt):
    """
    #######################################################################
            2.1.1) 국가 이름 형식 통일
    ######################################################################
    """
    
    tmp_vmt.loc[tmp_vmt[tmp_vmt.SRC1=='BOK'].index, 'COUNTRY'] = 'SOUTH_KOREA'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.SRC1=='MV'].index, 'COUNTRY'] = 'MARKET'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='US'].index, 'COUNTRY'] = 'UNITED_STATES'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.CATEGORY_NAME=='CDS'].index, 'COUNTRY'] = tmp_vmt[tmp_vmt.CATEGORY_NAME=='CDS'].VAR_DESC.apply(lambda x: x.split(' CDS')[0])
    tmp_vmt["COUNTRY"] = tmp_vmt["COUNTRY"].str.upper()
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='UNITED STATES'].index, 'COUNTRY'] = 'UNITED_STATES'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='SOUTH KOREA'].index, 'COUNTRY'] = 'SOUTH_KOREA'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='UNITED KINGDOM'].index, 'COUNTRY'] = 'UNITED_KINGDOM'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='SPIAN'].index, 'COUNTRY'] = 'SPAIN'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='WORLDFLAG'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='EURO ZONE'].index, 'COUNTRY'] = 'EUROPE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='WORLD'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='FRANCE'].index, 'COUNTRY'] = 'EUROPE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='GERMANY'].index, 'COUNTRY'] = 'EUROPE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='POLAND'].index, 'COUNTRY'] = 'EUROPE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='ITALY'].index, 'COUNTRY'] = 'EUROPE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='SPAIN'].index, 'COUNTRY'] = 'EUROPE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='RUSSIAN FEDERATION'].index, 'COUNTRY'] = 'RUSSIA'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='RUSSIAN FEDERATION'].index, 'COUNTRY'] = 'RUSSIA'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='HONG KONG'].index, 'COUNTRY'] = 'CHINA'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='HONGKONG'].index, 'COUNTRY'] = 'CHINA'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='MARKET'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='0'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='KOREA'].index, 'COUNTRY'] = 'SOUTH_KOREA'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='USA'].index, 'COUNTRY'] = 'UNITED_STATES'

    """
    #############################################################
            2-2) 국가 카테고리 중 GLOBAL 관련 카테고리 분류 일원화
    #############################################################
    """
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='EAFE & EM'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='EAFE'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='EMU EAFE'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='EMU'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='EM'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='FAR EAST'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='ASIA PACIFIC'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='PACIFIC'].index, 'COUNTRY'] = 'GLOBAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.COUNTRY=='RENAISSANCE'].index, 'COUNTRY'] = 'GLOBAL'

    tmp_vmt['KEY'] = tmp_vmt['COUNTRY']+'_' + tmp_vmt['CATEGORY_NAME']

    
    """
    ###########################################################
            2-3) 제반 카테고리 중 Global 관련 카테고리 재분류 
    ###########################################################
    """
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='0_FOREX'].index, 'KEY'] = 'GLOBAL_EXCHANGE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='0_DI'].index, 'KEY'] = 'GLOBAL_EXCHANGE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='MARKET_EXCHANGE'].index, 'KEY'] = 'GLOBAL_EXCHANGE'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='MARKET_INTEREST'].index, 'KEY'] = 'GLOBAL_INTEREST'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='0_MATERIAL'].index, 'KEY'] = 'GLOBAL_MATERIAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='0_BOND'].index, 'KEY'] = 'GLOBAL_BOND'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='MARKET_MATERIAL'].index, 'KEY'] = 'GLOBAL_MATERIAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='MARKET_STOCK'].index, 'KEY'] = 'GLOBAL_STOCK'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='MARKET_FOREX'].index, 'KEY'] = 'GLOBAL_EXCHANGE'

    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='WORLD_MARKET'].index, 'KEY'] = 'GLOBAL_MARKET'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='WORLD_MATERIAL'].index, 'KEY'] = 'GLOBAL_MATERIAL'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='WORLD_ECON'].index, 'KEY'] = 'GLOBAL_ECON'

    
    """
    ###########################################################
            2-3) 국가별 CDS > GLOBAL CDS로 일원화 
    ###########################################################
    """
    
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='HONGKONG_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='POLAND_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='UNITED_KINGDOM_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='AUSTRALIA_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='FRANCE_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='GERMANY_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='USA_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='ITALY_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='SPAIN_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='CHINA_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='INDIA_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='JAPAN_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='KOREA_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='RUSSIA_CDS'].index, 'KEY'] = 'GLOBAL_CDS'
    
    """
    ###########################################################
            2-4) 한국 관련 카테고리 이름 정형화
    ###########################################################
    """

    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='KOREA_ECON'].index, 'KEY'] = 'SOUTH_KOREA_ECON'
    tmp_vmt.loc[tmp_vmt[tmp_vmt.KEY=='KOREA_EXIMPORT'].index, 'KEY'] = 'SOUTH_KOREA_EXIMPORT'
    tmp_vmt.drop(columns=['SRC1', 'COUNTRY', 'CATEGORY_NAME'], inplace=True)
    
    return tmp_vmt

"""
############################
  2.2)  성능 평가 함수
############################
"""
def assess_model(result, correct, cmb_flag = 0):
    
    """
    #############################################################################################################
     2.2.1) Input  : 모델 결과 Table  /  산출 타입 (CORRECT_YN = 0, 1, 2, 3) /  산출 모델 (DLN, DPRO, DENS, DCMB)
     2.2.2) Output : 모델 성능 테이블, 방향 정확도 테이블, 계단식 결과 (각 M+1, M+4 1개 씩) 
    #############################################################################################################
    """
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

"""
###################################
  2.3)  변수 별 변동 여부 판단 함수
###################################
"""
def func(date_lst):
    """
    #############################################################################################################
     2.3.1) Input  : 날짜 리스트 (ex. ['2023-07-04', '2023-07-05'])
     2.3.2) Output : 최근 20일의 표준편차가 과거 20일의 Boot-Strap 된 표준편차의 상위 95%수준인 경우 변동으로 정의
    #############################################################################################################
    """
    global_lst = []
    for date in tqdm(date_lst):
        df_bs = pd.DataFrame()
        daily_df_std_train = daily_df_std.loc[:date].iloc[:-20]
        daily_df_std_test = daily_df_std.loc[daily_df_std_train.index[-1]:].iloc[1:21]
        for e in daily_df_std.columns:
            df_bs[e] = sampling(daily_df_std_train[e])
        mu = df_bs.mean()
        sigma = df_bs.std()
        p_lst = pd.Series(list(map(lambda x, mu, sigma: norm.cdf(x, loc=mu, scale=sigma),
                                   daily_df_std_test.std().values,
                                   mu, sigma)), index=daily_df_std_test.columns)

        daily_df_std_train.index = pd.to_datetime(daily_df_std_train.index)
        daily_df_std_test.index = pd.to_datetime(daily_df_std_test.index)
        daily_df.index = pd.to_datetime(daily_df.index)
        global_lst.append(p_lst[p_lst > 0.95].index)
    return global_lst

"""
##############################################################
#                     3.  기본 설정 및 경로 세팅               #
##############################################################
"""
target_db = 1
target = dbh.select_data('TARGET', dest=1).set_index('DATE').USDKRW
cmb_table = 'DCMB_PRED_RSLT'
market_table = 'MARKET_PRED_RSLT'

today = sys.argv[1]
save_path = dlp.dataset_paths['AML'] + '/MARKET/'
save_path2 = dlp.dataset_paths['LOG'] + '/MARKET/'
if not os.path.exists(save_path):
    os.makedirs(save_path)
if not os.path.exists(save_path2):
    os.makedirs(save_path2)


"""
###############################################################
#             4. DAILY BULK 데이터 수집 및 통합               #
###############################################################
"""

dataset_path = [e for e in sorted(glob(f"{sorted(glob(dlp.dataset_paths['PREP']+f'/data/prep/DONE{today}*'))[-1]}/*")) if '_D' in e]
dataset_path += [e for e in sorted(glob(f"{sorted(glob(dlp.dataset_paths['PREP']+f'/data/prep/DONE{today}*'))[-1]}/*")) if 'INV' in e]
daily_df =pd.DataFrame()

for path in tqdm(dataset_path):
    dataset = pd.read_csv(path, index_col=0)
    daily_df = pd.concat([daily_df, dataset], axis=1)
    
daily_df['TARGET'] = target.loc[target.index.intersection(daily_df.index)]

daily_df_1diff = daily_df.diff(1)
daily_df_1diff.fillna(0)
for e in daily_df_1diff.columns:
    daily_df.loc[daily_df_1diff[daily_df_1diff[e] == 0].index, e] = np.nan
daily_df = daily_df.interpolate(method='linear')
daily_df_std = daily_df.rolling(20).std().dropna()

target.index = pd.to_datetime(target.index)

date_lst = list(map(lambda x: str(x)[:10], pd.date_range(start='2017-01-01', end=today, freq='b')))

date_lst_lst = []
for i in range(5):
    date_lst_lst.append(date_lst[i*len(date_lst)//5:(i+1)*len(date_lst)//5])
    

"""
###############################################################
#             5. 최근 변수의 상대적 변동성 측정                 #
###############################################################
"""

if today in list(map(lambda x: str(x)[:10], pd.date_range(start='2020-07-01', end=today, freq='W-MON'))):
    """
    ##################################################################################################################################
      5.1 만약 오늘이 월요일이라면 지난주의 변수 별 변동 여부 산출 > 폴더 생성 > 지난 주 결과에 이번 주 결과 추가하여 신규 변수 변동 결과 업로드
        > 표준편차 기준 급변동 존재 여부 판단 (95%)
        > 변동 시 1, 아니면 0, 기존에 변동하지 않았던 변수가 신규로 추가될 경우 NaN
    ##################################################################################################################################
    """
    save_path = dlp.dataset_paths['AML'] + '/MARKET/'
    save_path2 = dlp.dataset_paths['LOG'] + '/MARKET/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if not os.path.exists(save_path2):
        os.makedirs(save_path2)
        
        
    save_path = dlp.dataset_paths['AML'] + '/MARKET/' + today
    save_path2 = dlp.dataset_paths['LOG'] + '/MARKET/' + today
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if not os.path.exists(save_path2):
        os.makedirs(save_path2)
    
    date_lst = list(map(lambda x: str(x)[:10], pd.date_range(end=today, periods=5, freq='b')))
    global_lst = func(date_lst)
    
    df = pd.read_csv(sorted(glob(dlp.dataset_paths['AML'] + '/MARKET/*/df_global_lst*'))[-1], index_col=0)
    df_global_lst = pd.DataFrame(columns=list(set(list(df.columns)+sum([list(e) for e in global_lst], []))))
    

    for i, date in enumerate(tqdm(date_lst)):
        df_global_lst.loc[date, list(global_lst[i])] = 1

    df_global_lst = df.append(df_global_lst)
    df_global_lst = df_global_lst[~df_global_lst.index.duplicated(keep='last')]

    df_global_lst.to_csv(f'{save_path}/df_global_lst.csv')
    df_global_lst.to_csv(f'{save_path2}/df_global_lst.csv')
else:
    """
    #####################################################################################
        5.2)  만약 오늘이 월요일이 아니라면 이번 주 월요일에 생성된 변수 변동 여부 결과 Load
    #####################################################################################
    """
    save_path = dlp.dataset_paths['AML'] + '/MARKET/'
    save_path2 = dlp.dataset_paths['LOG'] + '/MARKET/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if not os.path.exists(save_path2):
        os.makedirs(save_path2)
        
        
    save_path = dlp.dataset_paths['AML'] + '/MARKET/' + today
    save_path2 = dlp.dataset_paths['LOG'] + '/MARKET/' + today
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if not os.path.exists(save_path2):
        os.makedirs(save_path2)
    monday = list(map(lambda x: str(x)[:10], pd.date_range(start='2020-07-01', end=today, freq='W-MON')))[-1]
    path = glob(dlp.dataset_paths['AML'] + f'/MARKET/{monday}/df_global_lst.csv')[0]
    df_global_lst = pd.read_csv(path, index_col=0)
    df_global_lst = df_global_lst[~df_global_lst.index.duplicated(keep='last')]


"""
############################################################
              6. 달러원 환율의 변동성 측정
############################################################
"""

global_lst = [df_global_lst.loc[e].dropna().index for e in df_global_lst.index]

var_exchg_date = []

for date in tqdm(df_global_lst.index):
    df_bs = pd.DataFrame()
    daily_df_std_train = daily_df_std.loc[:date].iloc[:-20]
    daily_df_std_test = daily_df_std.loc[daily_df_std_train.index[-1]:].iloc[1:21]
    df_bs[daily_df_std.columns[-1]] = sampling(daily_df_std_train[daily_df_std.columns[-1]])

    mu = df_bs.mean()[-1]
    sigma = df_bs.std()[-1]
    p_val = norm.cdf(daily_df_std_test.std().values[-1], loc=mu, scale=sigma)
    
    if p_val > 0.95:
        var_exchg_date.append(date)

"""
####################################################################
              7. 환율 관련 정보 DB 적재 기능 (중도 요건 추가)                         
####################################################################
"""
    

p_val_lst = []

target_df = pd.DataFrame(index=target.index)
target_df['USDKRW'] = target
target_df['USDKRW_20MEAN'] = target_df['USDKRW'].rolling(20).mean()
target_df['USDKRW_20STD'] = target_df['USDKRW'].rolling(20).std()
target_df = target_df.dropna()


for date in tqdm(target_df.loc['2017-01-01':].index):

    df_bs = pd.DataFrame()

    daily_df_std_train = target_df['USDKRW_20STD'].loc[:date].iloc[:-20]
    daily_df_std_test = target_df['USDKRW_20STD'].loc[daily_df_std_train.index[-1]:].iloc[1:21]


    df_bs = sampling(daily_df_std_train)

    mu = np.mean(df_bs)
    sigma = np.std(df_bs)

    p_val = norm.cdf(daily_df_std_test.std(), loc=mu, scale=sigma)
    p_val_lst.append(round((1-p_val)*100, 2))


target_df = target_df.loc['2017-01-01':]
target_df['USDKRW_20POS'] = p_val_lst
target_df.reset_index(inplace=True)
target_df['DATE'] = list(map(lambda x: str(x)[:10], target_df['DATE']))

target_df = target_df.set_index('DATE').loc['2017-01-01':today].reset_index()
df = pd.read_csv([e for e in glob(sorted(glob(dlp.dataset_paths['PREP'] + '/data/prep/*'))[-1]+'/*') if 'BOK_D' in e][0], index_col=0, encoding='cp949')


"""
##############################################################
              8. 환율 매매 기준율 추가                          
##############################################################
"""

target_df['USDKRW_RATE'] = df[['BOK$731Y001$0000001$D']].loc[df[['BOK$731Y001$0000001$D']].index.intersection(target_df.DATE.values)].values
target_df['VIEW_MONTH'] = [pd.to_datetime(x).strftime('%Y-%m') for x in target_df['DATE']]
target_df = target_df[["DATE", "VIEW_MONTH","USDKRW_RATE", "USDKRW", "USDKRW_20MEAN", "USDKRW_20STD", "USDKRW_20POS"]]

if not os.path.exists(dlp.dataset_paths['AML']+f'/data/opr/{today}'):
    os.makedirs(dlp.dataset_paths['AML']+f'/data/opr/{today}')

dbh.select_data("DTARGET", dest=1).to_csv(dlp.dataset_paths['AML']+f'/data/opr/{today}/DTARGET.csv')
# dbh.truncate_data('DTARGET', dest=1)

# if len(dbh.select_data('DTARGET', dest=1)) == 0:
#     dbh.save_data(target_df, 'DTARGET', dest=1)
# else:
#     for date in sorted(set(target_df.DATE).difference(dbh.select_data('DTARGET', dest=1).DATE)):
#         dbh.save_data(target_df[target_df.DATE == e], 'DTARGET', dest=1)
        

"""
##############################################################
              9. 변동이 컸던 변수들의 카테고리 분류              
##############################################################
"""

################################
#    9.1) META 정보 수정 1차     #
################################

dicts = []
vmt = dbh.select_data('VAR_META', dest=1)
vmt.loc[vmt[vmt.CATEGORY_NAME == '0'].index, 'CATEGORY_NAME'] = '외환'
vmt['CATEGORY_NAME'] = vmt.CATEGORY_NAME.apply(lambda x: 'FOREX' if x == '외환'
                        else 'CURRENCY' if x == '통화'
                        else 'INTEREST' if x == '금리'
                        else 'BOND' if x == '채권'
                        else 'ECON' if x == '경제'
                        else 'IMEXPORT' if x == '수출입'
                        else 'PRICE' if x == '물가'
                        else 'TRIAL' if x == '심리'
                        else 'PAYMENT' if x == '결제'
                        else 'EXCHANGE' if x == '환율'
                        else 'MARKET' if x == '시장'
                        else 'MATERIAL' if x == '원자재'
                        else 'NEWS' if x == '뉴스'
                        else 'DI' if x == '달러인덱스'
                        else 'STOCK' if x == '금융상품'
                        else 'CDS')


################################
#    9.2) META 정보 수정 2차    #
################################

df_temp = pd.DataFrame()
df_tmp = pd.DataFrame()
for i in tqdm(range(len(global_lst))):
    
    vars_ = [e for e in global_lst[i] if '_OPEN' not in e and '_HIGH' not in e and '_LOW' not in e ]
    d = dict()
    
    for e in vars_:
        if '_' in e:
            d[e.split('_')[0]] = []
    for e in vars_:
        if '_' in e:
            d[e.split('_')[0]].append(e.split('_')[-1])
            
    body = set([e.split('_')[0] for e in global_lst[i] if '_OPEN' not in e and '_HIGH' not in e and '_LOW' not in e ]).difference(['TARGET'])
    tmp_vmt = vmt.set_index('VAR_NAME').loc[body][['SRC1', 'COUNTRY','CATEGORY_NAME', 'VAR_DESC']]
    
    tmp_vmt = prep_tmp_vmt(tmp_vmt)
    df_temp = df_temp.append(tmp_vmt.groupby('KEY').count().rename(columns={'VAR_DESC':df_global_lst.index[i]}).T)
    
    for key in d.keys():
        df_temp[tmp_vmt.loc[key].KEY] += (len(d[key])-1)
    dicts.append(d)
    tmp_df = tmp_vmt.reset_index()
    tmp_df['Date'] = df_global_lst.index[i]
    
    df_tmp = df_tmp.append(tmp_df)
df_temp = df_temp.fillna(0)


###################################
#    9.3) 변동 카테고리 수기 분류    #
###################################

all_lst = ['CHINA_BOND','CHINA_EXCHANGE','CHINA_FOREX','CHINA_MARKET',
           'CHINA_NEWS','EUROPE_BOND','EUROPE_EXCHANGE','EUROPE_MARKET',
           'EUROPE_MATERIAL','GLOBAL_CDS','GLOBAL_EXCHANGE','GLOBAL_INTEREST',
           'GLOBAL_MARKET','GLOBAL_MATERIAL','GLOBAL_NEWS','INDIA_BOND','INDIA_EXCHANGE',
           'INDIA_FOREX','INDIA_MARKET','INDIA_NEWS','JAPAN_BOND','JAPAN_EXCHANGE',
           'JAPAN_MARKET','JAPAN_NEWS','RUSSIA_BOND','RUSSIA_EXCHANGE','RUSSIA_FOREX',
           'RUSSIA_MARKET','SOUTH_KOREA_BOND','SOUTH_KOREA_ECON','SOUTH_KOREA_EXCHANGE',
           'SOUTH_KOREA_INTEREST','SOUTH_KOREA_MARKET','SOUTH_KOREA_NEWS','SOUTH_KOREA_TRIAL',
           'UNITED_KINGDOM_BOND','UNITED_KINGDOM_EXCHANGE','UNITED_KINGDOM_MARKET','UNITED_KINGDOM_NEWS',
           'UNITED_STATES_BOND','UNITED_STATES_ECON','UNITED_STATES_EXCHANGE',
           'UNITED_STATES_FOREX','UNITED_STATES_MARKET','UNITED_STATES_NEWS']

all_lst_kor = ['중국_채권', '중국_환율', '중국_외환', '중국_시장',
               '중국_뉴스','유럽_채권','유럽_환율','유럽_시장',
               '유럽_원자재','전세계_CDS','전세계_환율','전세계_금리',
               '전세계_시장','전세계_원자재','전세계_뉴스','인도_채권','인도_환율',
               '인도_외환','인도_시장','인도_뉴스','일본_채권','일본_환율',
               '일본_시장','일본_뉴스','러시아_채권','러시아_환율','러시아_외환',
               '러시아_시장','한국_채권','한국_경제','한국_환율',
               '한국_금리','한국_시장','한국_뉴스','한국_심리지수',
               '영국_채권','영국_환율','영국_시장','영국_뉴스',
               '미국_채권','미국_경제','미국_환율',
               '미국_외환','미국_시장','미국_뉴스']

"""
######################################################################
              10. 유의한 변동성 카테고리 추출                   
######################################################################
"""

df_temp = df_temp[df_temp.columns.intersection(all_lst)]
df_temp_scld = (df_temp - df_temp.mean())/df_temp.std()
df_temp_scld_signal = (df_temp_scld > 2).T.sum()/len(df_temp_scld.columns)
df_temp_overthan_2sigma = (df_temp_scld > 1.5)
df_temp.loc[df_temp_scld.index[df_temp_scld[df_temp_overthan_2sigma].fillna(0).T.sum() != 0]].tail()

df_temp_overthan_2sigma = pd.DataFrame()

for i, idx in tqdm(enumerate(df_temp.index)):
    if i < 20: continue;
    df_temp_scld = (df_temp.loc[:idx] - df_temp.loc[:idx].mean())/df_temp.loc[:idx].std()
    df_temp_overthan_2sigma = df_temp_overthan_2sigma.append((df_temp_scld > 1.5).iloc[-1])

"""
#####################################################################
              11. 변동성 카테고리 TF-IDF 측정                 
#####################################################################
"""

######################################
#       11.1) 기본 TF-IDF 측정        #
######################################

dic = dict()
for idx in df_temp_overthan_2sigma.index:
    base = [e for e in df_temp_overthan_2sigma.loc[idx].index if df_temp_overthan_2sigma.loc[idx].loc[e] == True]
    if len(base) == 0:
        continue
    dic[idx] = base


word_lst = []
for e in dic.keys():
    word_lst.append(dic[e])
    

LDA_df = pd.DataFrame(columns = list(set(sum(word_lst, []))))
for e in dic.keys():
    for value in dic[e]:
        LDA_df.loc[e, value] = 1

documents = list(map(lambda x: ' '.join(x), word_lst))
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)
feature_names = vectorizer.get_feature_names()
tf_idf = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names, index=LDA_df.index).T


###################################################
#     11.2)  일별 카테고리별 TF-IDF 점수 산출        #
###################################################

scaler = MinMaxScaler((0, 100))
scaled_data = scaler.fit_transform(tf_idf.values.T)

df_tf_idf_score = pd.DataFrame(scaled_data.T, index=tf_idf.index, columns=tf_idf.columns)

for i in df_tf_idf_score.index:
    for j in df_tf_idf_score.columns:
        if df_tf_idf_score.loc[i, j] == 0:
            df_tf_idf_score.loc[i, j] = np.nan


"""
######################################################################
#             12. M+1 기준 Alarm 산출                       #
######################################################################
"""

#############################################
#      12.1) 현행 CMB 모델 예측 성능 산출      #
#############################################


CMB_PRED_RSLT = dbh.select_data(cmb_table, dest=target_db)
CMB_PRED_RSLT = CMB_PRED_RSLT[CMB_PRED_RSLT.CORRECT_YN==1]
CMB_PRED_RSLT['KEY'] = CMB_PRED_RSLT['PRED_TARGET_DATE'] + CMB_PRED_RSLT['PRED_DATE'] + CMB_PRED_RSLT['PRED_TARGET_POINT']
CMB_PRED_RSLT.drop_duplicates('KEY', keep='last', inplace=True)
CMB_PRED_RSLT.drop(columns = ['KEY'], inplace=True)


target = dbh.select_data('TARGET', 1)
target.set_index('DATE',inplace = True)
target = pd.DataFrame(target.loc[:,'USDKRW'])
target.index = pd.to_datetime(target.index)
cmb_a1, cmb_a4, cmb_d1, cmb_d4, cmb_s1, cmb_s4 = assess_model(CMB_PRED_RSLT, 1 , 1) # CORRECT_YN == 1 기준


###################################################
#    12.2) 현행 CMB 모델 예측 성능 DB 업데이트       #
###################################################


cmb_a1_w = pd.DataFrame()

for a, b in zip(pd.date_range(start='2020-07-06', end=today, freq='W-MON'), pd.date_range(start='2020-07-06', end=str(pd.to_datetime(today)+BDay(5))[:10], freq='W-FRI')):
    st = str(a)[:10]
    ed = str(b)[:10]
    
    cmb_a1_w = cmb_a1_w.append(pd.DataFrame(cmb_a1.loc[st:ed].mean(), columns=[st]).T)
cmb_a1 = cmb_a1_w

cmb_lst = []

df_tmp_tmp = pd.DataFrame()
df_tmp = pd.DataFrame()

for threhshold in [10]:
    idxx = 0
    dates = list(map(lambda x: '/'.join(x.split('/')[:-1]).split('DONE')[-1], sorted(glob(dlp.dataset_paths['PREP']+'/data/prep/DONE2*/df_input_M+1*'))))
    real_dates = []
    ccnt = 0

    ddict = dict()

    cmb_a1['SIGNAL'] = np.nan
    cmb_a1['SIGNAL_DESC'] = np.nan

    for date in tqdm(list(map(lambda x: str(x)[:10], pd.date_range(start='2017-01-01', end=today, freq='W-MON')))):

        """
        #################################################
        #    12.2.1) META 정보 수정 1 ~ 2차 재반복      #
        #################################################
        """
        
        if date > dates[idxx]:
            idxx += 1
        df_var70 = pd.read_csv(sorted(glob(dlp.dataset_paths['PREP']+'/data/prep/DONE{}/df_input_M+1_v{}.csv*'.format(dates[idxx],
                                                                                                               dates[idxx])))[-1], index_col=0).columns
        tmp_vmt = vmt.set_index('VAR_NAME').loc[set(df_var70.map(lambda x: x.split('^')[0]).map(lambda x: x.split('_')[0]))][['SRC1',
                                                                                                                              'COUNTRY',
                                                                                                                              'CATEGORY_NAME',
                                                                                                                              'VAR_DESC']]
        tmp_vmt = prep_tmp_vmt(tmp_vmt)

        dict_m1 = dict()
        
        """
        ########################################################################
        #      12.2.2) 일자별 타겟 변동 + 시장 변동 + 모델 변수 변동 여부 확정       #
        ########################################################################
        """

        if date in df_tf_idf_score.columns: # 변수 변동 O
            cnt = 0
            for i in range(len(tmp_vmt)):
                if tmp_vmt.iloc[i].KEY in df_tf_idf_score[date].dropna().index.str.upper():
                    dict_m1[tmp_vmt.iloc[i].KEY+'_{}'.format(i)] = tmp_vmt.iloc[i].name
                    cnt+=1
            df_tmp = pd.DataFrame()
            for key in dict_m1.keys():
                desc = vmt[vmt.VAR_NAME==dict_m1[key]].VAR_DESC.values[0]

                VAR_NAME_TI_LST = sorted(set([a for a in df_var70 if dict_m1[key] in a]))

                for var_ti in VAR_NAME_TI_LST:
                    df_tmp = df_tmp.append(pd.DataFrame([key, dict_m1[key], desc, var_ti],
                                                        columns=[date],
                                                        index=['CATEGORY', 'VAR_NAME', 'VAR_DESC', 'VAR_NAME_TI']).T)

            if date in df_tf_idf_score.columns.intersection(var_exchg_date): # 변수 변동 카테고리 O and 환율 변동 
                if len(dict_m1.keys()) >= threhshold: # 변수 변동 카테고리에 중요변수 有
                    real_dates.append(date)

                    cmb_a1.loc[date, 'SIGNAL'] = 1
                    cmb_a1.loc[date, 'SIGNAL_DESC'] = 'TARGET_{O}_CAT_{O}_MODEL_{O}'
                    ccnt += 1
                else: # 변수 변동 카테고리에 중요변수 X
                    cmb_a1.loc[date, 'SIGNAL'] = -1
                    cmb_a1.loc[date, 'SIGNAL_DESC'] = 'TARGET_{O}_CAT_{O}_MODEL_{X}'

            else:
                if len(dict_m1.keys()) >= threhshold: # 변수 변동 카테고리에 중요변수 有
                    real_dates.append(date)
                    ccnt += 1
                    cmb_a1.loc[date, 'SIGNAL'] = -1
                    cmb_a1.loc[date, 'SIGNAL_DESC'] = "TARGET_{X}_CAT_{O}_MODEL_{O}"
                else:
                    cmb_a1.loc[date, 'SIGNAL'] = 0
                    cmb_a1.loc[date, 'SIGNAL_DESC'] = "TARGET_{X}_CAT_{O}_MODEL_{X}"

        else: #변수 변동 X
            if date in var_exchg_date:
                cmb_a1.loc[date, 'SIGNAL'] = -2
                cmb_a1.loc[date, 'SIGNAL_DESC'] = "TARGET_{O}_CAT_{X}_MODEL_{X}"
            else:
                cmb_a1.loc[date, 'SIGNAL'] = 1
                cmb_a1.loc[date, 'SIGNAL_DESC'] = "TARGET_{X}_CAT_{X}_MODEL_{X}"
                pass;
            
        ddict[date] = dict_m1
        if len(df_tmp) != 0: ddict[date] = dict(zip(df_tmp.CATEGORY, df_tmp.VAR_NAME_TI))
        df_tmp_tmp = df_tmp_tmp.append(df_tmp)
    cmb_lst.append(cmb_a1.copy())
    
df_tmp_tmp = df_tmp_tmp.reset_index().rename(columns={'index':'PRED_DATE'})
df_tmp_tmp["SRC"] = vmt.set_index('VAR_NAME').loc[df_tmp_tmp.VAR_NAME].SRC1.values
df_tmp_tmp["FREQ"] = vmt.set_index('VAR_NAME').loc[df_tmp_tmp.VAR_NAME].FREQ.values


"""
#################################################################
#              13. 변동 변수 DB TABLE 적재                        #
#################################################################
"""


dict_ = dict(zip(all_lst, all_lst_kor))
df_tmp_tmp["CATEGORY"] = list(map(lambda x: dict_['_'.join(x.split('_')[:-1])], df_tmp_tmp.CATEGORY))

bok_desc = list(map(lambda x: ' '.join(x.split(' ')[1:]), df_tmp_tmp[df_tmp_tmp.SRC=='BOK'].VAR_DESC.values))
df_tmp_tmp.loc[df_tmp_tmp[df_tmp_tmp.SRC=='BOK'].index, 'VAR_DESC'] = bok_desc

VARIABLE_TABLE = dbh.select_data('VARIABLE_TABLE', dest=target_db)

if len(VARIABLE_TABLE) == 0:
    dbh.save_data(df_tmp_tmp, 'VARIABLE_TABLE', dest=target_db)
else:
    for e in sorted(set(df_tmp_tmp.PRED_DATE).difference(VARIABLE_TABLE.PRED_DATE.unique())):
        dbh.save_data(df_tmp_tmp[df_tmp_tmp.PRED_DATE==e],
                      'VARIABLE_TABLE', dest=target_db)

df_tmp_tmp.to_csv('{}/VARIABLE_TABLE_DAILY_ALL.csv'.format(save_path))
df_tmp_tmp.to_csv('{}/VARIABLE_TABLE_DAILY_ALL.csv'.format(save_path2))
dbh.select_data('VARIABLE_TABLE', dest=target_db)


"""
######################################################################
#              14. 변동 카테고리 DB TABLE 적재                       #
######################################################################
"""


df_tmp = pd.DataFrame()
#for i, date in enumerate(sorted(list(map(lambda x: str(x)[:10], sorted(pd.date_range(start='2017-01-01', end=today, freq='W-MON')))))):
for i, date in enumerate(sorted(list(map(lambda x: str(x)[:10], sorted(pd.date_range(start='2017-01-01', end=today, freq='W-MON')))))):
    
    """
    ###############################################################################
    #         14.1) META 정보 수정 1 ~ 2차 재반복  > 전체 Daily 변수 Count        #
    ###############################################################################
    """
    
    df_cat_date = pd.DataFrame(index=all_lst)
    df_cat_date['THIS_WEEK'] = 0
    try: df_cat_date.loc[df_tf_idf_score.T.loc[date].dropna().index.str.upper(), 'THIS_WEEK'] = 1
    except: pass;
    df_cat_date['PRIOR_WEEK'] = 0
    
    df_cat_date = df_cat_date.reset_index().rename(columns={'index':'CATEGORY'})
    df_cat_date["PRED_DATE"] = [date]*len(df_cat_date)
    
    #####
    body = set(list(map(lambda x: x.split('_')[0], df_global_lst.loc[[date]].columns))).difference(['TARGET'])
    tmp_vmt = vmt.set_index('VAR_NAME').loc[body][['SRC1', 'COUNTRY','CATEGORY_NAME', 'VAR_DESC']]
    
    tmp_vmt = prep_tmp_vmt(tmp_vmt)
    
    all_count = tmp_vmt.groupby('KEY').count().rename(columns={'VAR_DESC':'ALL_COUNT'})
    
    """
    ##############################################################################
    #         14.1) META 정보 수정 1 ~ 2차 재반복    >   변동 변수 Count         #
    ##############################################################################
    """

    body = set(list(map(lambda x: x.split('_')[0], df_global_lst.loc[[date]].dropna(1).columns))).difference(['TARGET'])
    tmp_vmt = vmt.set_index('VAR_NAME').loc[body][['SRC1', 'COUNTRY','CATEGORY_NAME', 'VAR_DESC']]
    
    tmp_vmt = prep_tmp_vmt(tmp_vmt)
    
    var_count = tmp_vmt.groupby('KEY').count().rename(columns={'VAR_DESC':'VAR_COUNT'})

    
    
    summary = pd.merge(var_count, all_count, how='outer', left_index=True, right_index=True).fillna(0)
    summary = summary.loc[summary.index.intersection(all_lst)]
    summary['VOLATILITY_STATUS'] = list(map(lambda x,y: "{:d} / {:d}".format(int(x), int(y)), summary.VAR_COUNT, summary.ALL_COUNT))

    df_cat_date = pd.merge(df_cat_date, summary[['VOLATILITY_STATUS']], how='outer', left_on=['CATEGORY'], right_index=True).fillna('0 / 0')
    
    
    ##### 
    
    if i == 0: 
        df_tmp = df_tmp.append(df_cat_date.sort_values('THIS_WEEK', ascending=False))
        continue;
    
    prior_week = str(pd.date_range(end=date, periods=8)[0])[:10]
    
    intersect_cat = df_tmp[(df_tmp.PRED_DATE==prior_week)&(df_tmp.THIS_WEEK==1)].CATEGORY
    
    for cat in intersect_cat.values:
        df_cat_date.loc[df_cat_date[(df_cat_date.PRED_DATE==date)&(df_cat_date.CATEGORY==cat)].index, 'PRIOR_WEEK'] = 1
    df_tmp = df_tmp.append(df_cat_date.sort_values('THIS_WEEK', ascending=False))
    

"""
########################################################
#         15. 변동 카테고리 관련 DB 업데이트         #
########################################################
"""

df_tmp = df_tmp.reset_index(drop=True)
df_tmp['CATEGORY'] = list(map(lambda x: dict_['_'.join(x.split('_'))], df_tmp.CATEGORY))


CATEGORY_TABLE = dbh.select_data('CATEGORY_TABLE', dest=target_db)

if len(CATEGORY_TABLE) == 0:
    dbh.save_data(df_tmp, 'CATEGORY_TABLE', dest=target_db)
else:
    for e in sorted(set(df_tmp.PRED_DATE).difference(CATEGORY_TABLE.PRED_DATE.unique())):
        dbh.save_data(df_tmp[df_tmp.PRED_DATE==e],
                      'CATEGORY_TABLE', dest=target_db)

df_tmp.to_csv('{}/CATEGORY_TABLE_DAILY_ALL.csv'.format(save_path))
df_tmp.to_csv('{}/CATEGORY_TABLE_DAILY_ALL.csv'.format(save_path2))


cmb = cmb_lst[0].sort_index().loc['2020-07-06':]
cmb = cmb.reset_index().rename(columns={'index': 'PRED_TARGET_DATE'})

cmb['PRED_DATE'] = today
cmb['MODEL_ID'] = f'MARKET{today}'
cmb.drop(columns=['MAE', 'MSE',
                  'RMSE', 'CORR',
                  'RMSLE', 'MAPE'], inplace=True)

cmb['PRED_TARGET_YM'] = cmb['PRED_TARGET_DATE'].apply(lambda x: '-'.join(x.split('-')[:-1]))

cmb = cmb[['MODEL_ID', 'PRED_DATE',
           'PRED_TARGET_DATE', 'PRED_TARGET_YM', 'SIGNAL',
           'SIGNAL_DESC']]

cmb.to_csv('{}/result_summary_signal.csv'.format(save_path))
cmb.to_csv('{}/result_summary_signal.csv'.format(save_path2))


## MOD_TAG: lst_start_middle이 맞는지에 따라 수정

dbh.save_data(cmb, market_table, target_db)
