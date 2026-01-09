#!/usr/bin/env python
# coding: utf-8

'''
해당 파일은 Crack 가격 예측을 목적으로 활용되는 데이터들을 수집하기 위한 함수이다.
'''

########################################################################################################
# #### 00. Import Package
# #######################################################################################################
import sys

from datetime import datetime
from datetime import timedelta
from dateutil.relativedelta import relativedelta


import pandas as pd
import dlp
import os
# import shutil
from pathlib import Path
import time
import numpy as np
from pandas.tseries.offsets import BDay

from crack_packages import DBOpenCrack
from crack_packages.crawling_function_gdelt import *

# from crack_packages.DBHelper import *
from chvs_lib33.chvs_request import *
from chvs_lib33.chvs_date import *

from eyai import eia_api
# from eyai import util as ut
from functools import reduce
import multiprocessing
from glob import glob


dbo = DBOpenCrack.DBOpenCrack(False, 'RECENT')

#######################################################################################################
# ##### 01. create_daily_dir : 납사_VAR 데이터셋에 일별 폴더 및 하위폴더 생성
# ######################################################################################################
def create_daily_dir(TODAY):
    """
    Description : 납사_VAR 데이터셋에 일별 폴더 및 하위폴더 생성
    input : None
    return : None
    """
    
    DS_PATH_VAR = dlp.dataset_paths['BULKDATA']
    ROOT_PATH = DS_PATH_VAR+'/data/'
#     ROOT_PATH = DS_PATH_VAR+'/data/TEST/' ## TEST용

    VAR_VER = 'v'+TODAY
    
    for FOLDER1 in ['COMMON', 'CRACK']:
        for FOLDER2 in ['BULK', 'UPDATE']:
            # vYYYY-MM-dd 폴더 생성
            # > 하위 폴더 BULK 생성
            # > 하위 폴더 UPDATE 생성
            VAR_PATH = os.path.join(ROOT_PATH, FOLDER1, VAR_VER, FOLDER2)
            if not os.path.exists(VAR_PATH):
                print(f'Creating {VAR_PATH}')
                os.makedirs(VAR_PATH)
            
            if FOLDER2 == 'UPDATE':
                CHECK_PATH = os.path.join(ROOT_PATH, FOLDER1, VAR_VER, FOLDER2, 'CHECK')
                if not os.path.exists(CHECK_PATH):
                    print(f'Creating {CHECK_PATH}')
                    os.makedirs(CHECK_PATH)


#######################################################################################################
# ### 02. crawler_GDELT : GDELT Data Crawling(old version = get_gdelt)
# ######################################################################################################
def crawler_GDELT(TODAY__):
    dbo = DBOpenCrack.DBOpenCrack(False, 'RECENT')
    var_meta = dbo.select_from_var_meta()
    src1 = 'GDELT'; src2 = 'GKG'
    var_meta = var_meta[(var_meta.SRC1 == src1) & (var_meta.SRC2 == src2)]
    var_meta = var_meta[(var_meta.USE_CRACK == 1)|(var_meta.USE_KOREX == 1)]
    
    root = dlp.dataset_paths['BULKDATA'] + '/data/COMMON/'
#     root = dlp.dataset_paths['BULKDATA'] + '/data/TEST/COMMON/' ## TEST용

    ''' 1. GDELT GKG '''
    # 시작/종료 일자 지정 (일별 수집 가정, D-1 일자로 고정)
    ##################################################################################################################################
    today = TODAY__
    today_search = (pd.to_datetime(TODAY__) - timedelta(days=1)).strftime('%F')
    prev_day = (pd.to_datetime(today_search) - timedelta(days=6)).strftime('%F')
    ##################################################################################################################################

    start_date = pd.to_datetime(prev_day) 
    end_date = pd.to_datetime(today_search) ## GKG 종료 

    dates = pd.date_range(start_date,end_date,freq='D') ## 일단위로 생성
    dates = list(map(lambda x: str(x.year) + ' ' + str(x.month).zfill(2) + ' ' + str(x.day).zfill(2), dates))

    #####################################################################################################################################
    file_update_gkg = f'{root}v{today}/UPDATE/UPDATE_GDELT_GKG_D_v{today}.csv'

    #####################################################################################################################################
    # GDELT Filter 데이터 로딩
    gdelt_filter = pd.read_csv(f'{dlp.dataset_paths["BULKDATA"]}/meta/LGC_META_GDELT_FILTD.csv', encoding='cp949', index_col=0)
    gdelt_filter_use = gdelt_filter.loc[(gdelt_filter.FILTER_TYPE.isin(['country','keyword'])) &         # 필터 종류 : 국가/키워드
                                        ((gdelt_filter.AM_YN == 'Y') | (gdelt_filter.PC_YN == 'Y'))]     # 첨단 및 석화 대상
    keyword_list = np.unique(list(np.where(gdelt_filter_use.FILTER_TYPE == 'country', gdelt_filter_use.COUNTRY_NAME, gdelt_filter_use.FILTER_CONTENT)))
    #####################################################################################################################################
    # 대상 데이터 지정 -> 'gkg' 로 고정
    d_type = 'gkg'
    # gdelt class 생성
    gd = gdelt()

    # 데이터 Crawling
    print(f'{d_type}\n수집 대상 테마 : {len(theme_list)}개 \n수집 대상 기간 : {min(dates)} ~ {max(dates)} ({len(dates)} timestamps)') 
    final_list = []
    for i,d_val in enumerate(dates):
        print(f'\n[{d_val}]')
        try:
            final  = gd.Search_v2(d_val,table=d_type,theme_list=theme_list) # 조회하는 일자의 gkg 정보, theme_list를 탐색
            print(f'  총 기사 수 : {final.shape[0]}개')
            final_list.append(final)
            del final
       # 에러 발생 시, 20초 타임 슬립 후 재실행
        except Exception as e:
            print(e)            
            print("  time sleep (20) starting...")
            time.sleep(20)
            final  = gd.Search_v2(d_val,table=d_type,theme_list=theme_list)
            print(f'  총 기사 수 : {final.shape[0]}개')
            final_list.append(final)
            del final
        del i, d_val
    final_list = pd.concat(final_list).reset_index(drop=True)

    # 데이터 정제
    # 1. 일별테마별 중복기사 제거
    # DATETIME 컬럼 생성 및 DATE 컬럼 수정
    final_list['DATETIME'] = final_list['DATE'].astype(str).str[:14]
    final_list['DATE'] = pd.to_datetime(final_list['DATETIME']).dt.strftime('%Y-%m-%d')

    # URL 기준 중복 제거
    print(f'중복제거 전 : {final_list.shape}')
    final_list['title'] = final_list['DocumentIdentifier'].str.rstrip('/').str.split('/').str[-1]
    final_list = final_list[~final_list.duplicated(subset=["DATE", "title", "theme"],keep='first')]
    final_list = final_list.drop('title',axis=1)
    print(f'중복제거 후 : {final_list.shape}')


    # 2. 어조 및 극성도 컬럼 생성
    # 컬럼 분리 및 불필요 컬럼 제거
    tone_tmp = final_list['V2Tone'].astype(str).str.split(',',expand=True)
    tone_tmp.columns = ['tone','positive_sc','negative_sc','polarity','act_ref_ds','sg_ref_ds','word_cnt']
    tone_tmp = tone_tmp.drop(['positive_sc','negative_sc','act_ref_ds','sg_ref_ds','word_cnt'],axis=1)

    # float type 변경
    for col in tone_tmp:
        tone_tmp[col] = tone_tmp[col].astype(float)
        del col

    # 데이터 변경
    final_list = final_list.drop('V2Tone',axis=1)
    final_list = pd.concat([final_list,tone_tmp],axis=1)

    del tone_tmp
    gc.collect()


    # 국가 컬럼 생성
    ## 첨단 : US,AS,JA,IR,QA,LY,CH,GM,UK,CA,IN,FR,NO,RS,SA,AE,IZ,SN,KU,AR,CI,PE,BL,ZI,NL,SP,PL,IT,KS,TW,SW,FI,IC
    ## 환율 : US,JA,CH,UK,IN,KS
    ## 석화 : IR,SA
    country = ['AE', 'AR', 'AS', 'BL', 'CA', 'CH', 'CI', 'FI', 'FR', 'GM',
               'IC', 'IN', 'IR', 'IT', 'IZ', 'JA', 'KS', 'KU', 'LY', 'NL',
               'NO', 'PE', 'PL', 'QA', 'RS', 'SA', 'SN', 'SP', 'SW', 'TW',
               'UK', 'US', 'ZI']

    # 기사에 언급된 대상 국가 및 기사 인덱스 추출
    country_code = []
    index_l = []
    for n,i in enumerate(final_list.V2Locations):
        if len(i) > 0 :
            for k in i.split(";"):
                code = k.split('#')[2]
                if len(country_code) == 0:
                    if code in country:
                        country_code.append(code)
                        index_l.append(n)                
                else:
                    if (code in country) & (code != country_code[-1]):
                        country_code.append(code)
                        index_l.append(n)
                del k, code
        else:
            print(i)
        del n,i
    gc.collect()

    # 기사에 언급된 대상 국가 기준 국가(country) 컬럼 생성
    final_country = pd.DataFrame(list(zip(index_l,country_code)),columns=['index','country']).drop_duplicates()
    final_list.reset_index(drop=True,inplace=True)
    final_list_country = pd.merge(final_country, final_list, right_index=True, left_on='index', how='left')
    del final_country
    print(final_list_country.shape)
    # display(final_list_country.head(3))
    gc.collect()


    # 3. 테마별 기사 그룹핑
    theme_out_global = themes_groupby(final_list)
    theme_out_country = themes_groupby(final_list_country)


    # 4. 테이블 생성 (pivot/gdelt filter 테이블에 맞게 컬럼명 변경)
    # Table Pivoting & 컬럼명 변경 함수 적용
    pivot_global_cols_orig, pivot_global = pivot_rename(theme_out_global, gdelt_filter)
    pivot_country_cols_orig, pivot_country = pivot_rename(theme_out_country, gdelt_filter)

    #글로벌 데이터, 국가별 데이터 merge
    #merge 하기 전 데이터 수 체크
    print(pivot_global.shape[1]+pivot_country.shape[1])
    pivot_total = pd.merge(pivot_global,pivot_country,left_on="DATE",right_on="DATE",how='outer')
    pivot_total.reset_index(inplace=True)
    print(pivot_total.shape)


    # prev bulk 데이터 + update 데이터 조인
    gkg_daily = pivot_total.copy()
    gkg_daily.DATE = pd.to_datetime(gkg_daily.DATE)
    gkg_daily.rename(columns={'DATE': 'Date'}, inplace=True)
    gkg_daily.set_index('Date', inplace=True)

    bulknew_gkg = gkg_daily.reset_index().drop_duplicates('Date', keep='last').sort_values('Date', ignore_index=True).set_index('Date')

    # var_meta 기준 생성 가능한 컬럼 전체 생성 후, 크롤링 데이터에 조인
    a = list(var_meta.VAR_NAME_SEARCH)
    b = ['ART','ARTVOL','POLARITY','TONE']
    colist_all = []
    colist_drop = []
    
    for aa, bb in itertools.product(a, b):
        col  = 'GDELT$'+aa+'_'+bb
        colist_all.append(col)

    for col in colist_all:
        if col not in bulknew_gkg.columns:
            bulknew_gkg[col] = np.nan

    for col in bulknew_gkg.columns:
        if col not in colist_all:
            colist_drop.append(col)

    bulknew_gkg = bulknew_gkg[[col for col in bulknew_gkg.columns if col not in colist_drop]]

    # gkg daily 데이터 전체 컬럼 기준 업데이트
    gkg_daily = bulknew_gkg.sort_index(ascending=True)#.tail(7)

    # print(f'bulk data (GKG): {prevdata_gkg.shape}')
    print(f'update data (GKG): {gkg_daily.shape}')
    
    
    # GDELT GKG & TV 파일 저장
    # bulk & update 파일명 생성
    print(f'Exporting {file_update_gkg}')
    print(f'update data (GKG): {gkg_daily.shape}')
    gkg_daily.to_csv(file_update_gkg)
    print(gkg_daily.iloc[:2, :2])
    # print(f'bulk new data (GKG): {bulknew_gkg.shape}')

    
    ''' 1. GDELT TV '''
    # 시작 및 종료시점 지정
    ##################################################################################################################################
    # BULK 데이터 크롤링 시 주의 !!
    # - 시작 및 종료 시점 기간 차가 3년 이상이면 일별이 아닌, 월별 데이터 생성 
    #  >>> BULK 데이터 크롤링 시, 시작 및 종료 시점 기간 차 3년 미만으로 설정 필요

    # 일별 데이터 크롤링 시 주의 !!
    # - 시작 및 종료 시점 기간 차가 7일 이하면 일별이 아닌, 시간별 데이터 생성 
    #  >>> 시간대별 크롤링 후, 일별로 변환 작업 필요
    #  >>> 크롤링 가능한 가장 최신 데이터는 오늘 기준 2일 전 데이터 (D-2)
    #  >>> 크롤링 시작 시점 (startdatetime) 은 크롤링 하고자 하는 일자, 종료 시점 (enddatetime) 은 크롤링 하고자하는 일자 + 1일
    ##################################################################################################################################  
    today = TODAY__
    today_search = (pd.to_datetime(TODAY__) - timedelta(days=1)).strftime('%F')
    prev_day = (pd.to_datetime(today_search) - timedelta(days=6)).strftime('%Y-%m-%d')
    ##################################################################################################################################
    # 메타 로딩
    var_meta = dbo.select_from_var_meta()
    src1 = 'GDELT'; src2 = 'TV'
    var_meta = var_meta[(var_meta.SRC1 == src1) & (var_meta.SRC2 == src2)]
    var_meta = var_meta[(var_meta.USE_CRACK == 1)|(var_meta.USE_KOREX == 1)]
    
    startdatetime = pd.to_datetime(prev_day) 
    enddatetime = pd.to_datetime(today_search)
    startdatetime = (startdatetime - timedelta(days=2)).strftime('%Y%m%d000000') ## GDELT TV 시작
    enddatetime = (enddatetime - timedelta(days=2)).strftime('%Y%m%d000000') ## GDELT TV 종료

    file_update_tv = f'{root}v{today}/UPDATE/UPDATE_GDELT_TV_D_v{today}.csv'

    print("period:", startdatetime[:8],"~",enddatetime[:8])
    df_all = []
    df_cnt = 0
    keyword_nodata = []
    for i in keyword_list:
#     for i in keyword_list[:10]:
        # 키워드
        keywords_cols, keywords = make_keywords([i]) 
        # 컨텍스트 (''로 고정)
        context = make_context('')
        #print("context:", context)
        query = f"https://api.gdeltproject.org/api/v2/tv/tv?query={keywords}%20market:%22National%22" + \
            f"{context}&mode=timelinevol&format=csv&datanorm=perc&STARTDATETIME={startdatetime}&ENDDATETIME={enddatetime}"
        #print(query)
        r = requests.get(query, proxies=None, verify=False).content
        if r == b'\xef\xbb\xbf':
            keyword_nodata.append(i)
            continue 
        else:
            df = pd.read_csv(StringIO(r.decode('utf-8')))
            df['KEYWORD'] = i
            df.columns = ['Date','TV_STATION','TV_VOLUMN','KEYWORD']
            df_all.append(df)
            df_cnt+=df.shape[0]
            print(f"Keyword: {keywords}, 데이터 row count : {df.shape[0]}, 전체 데이터 row count : {df_cnt}")

    # 테이블 생성
    df_all = pd.concat(df_all).reset_index(drop=True)
    df_all.Date = pd.to_datetime(df_all.Date)

    # 시간대별 데이터를 평균내어 일별 데이터로 정리
    try:
        srs = [i.strftime("%Y-%m-%d") for i in df_all['Date']]
        df_all['Date'] = srs
    except:
        None

    tv_daily = df_all.pivot_table(index=df_all.Date,columns=["TV_STATION","KEYWORD"], values="TV_VOLUMN", aggfunc="mean")

    # 일별 데이터 미존재하여 크롤링 실패한 키워드
    print(f'데이터 미존재하여 크롤링 실패한 키워드 : \n{keyword_nodata}')

    gdelt_filter_use['FILTER_CONTENT_USE'] = list(np.where(gdelt_filter_use.FILTER_TYPE == 'country',gdelt_filter_use.COUNTRY_NAME,gdelt_filter_use.FILTER_CONTENT))
    gdelt_filter_use['FILTER_CONTENT_USE'] = gdelt_filter_use['FILTER_CONTENT_USE'].apply(lambda x: x.upper())

    # GDELT 필터에 맞게 컬럼명 변경
    pivot_cols = pd.DataFrame([tv_daily.columns.get_level_values(0),
                               tv_daily.columns.get_level_values(1).str.upper()]).T\
                               .rename(columns = {0:'station', 1:'keyword'}).reset_index()

    pivot_merge_filter = pd.merge(pivot_cols,
                                  gdelt_filter_use.loc[gdelt_filter_use['FILTER_TYPE'].isin(['keyword','country','station'])][['COUNTRY_NAME','FILTER_CONTENT','FILTER_CONTENT_ABBREV','FILTER_CONTENT_USE']].apply(lambda x: x.str.upper()),
                                  left_on = 'keyword', right_on = 'FILTER_CONTENT_USE', how = 'left')

    pivot_merge_filter['colname'] = 'GDELT$' + pivot_merge_filter['station'] + '$' + \
                                         pivot_merge_filter['FILTER_CONTENT_ABBREV'] + '_TVVOL'

    tv_daily.columns = list(pivot_merge_filter[['colname','index']].sort_values('index',ascending=True).colname)
    tv_daily.reset_index(inplace=True)
    tv_daily.set_index(['Date'], inplace=True)
    tv_daily.index = pd.to_datetime(tv_daily.index)

    bulknew_tv = tv_daily.reset_index().sort_values('Date', ignore_index=True).set_index('Date')
    print(bulknew_tv.shape)

    print(f'update data (TV): {tv_daily.shape}')
    
    # var_meta 기준 생성 가능한 컬럼 전체 생성 후, 크롤링 데이터에 조인
    a = list(var_meta.VAR_NAME_SEARCH)
    b = ['TVVOL']
    colist_all = []
    colist_drop = []
    
    for aa, bb in itertools.product(a, b):
        col  = 'GDELT$'+aa+'_'+bb
        colist_all.append(col)

    for col in colist_all:
        if col not in bulknew_tv.columns:
            bulknew_tv[col] = np.nan

    for col in bulknew_tv.columns:
        if col not in colist_all:
            colist_drop.append(col)

    bulknew_tv = bulknew_tv[[col for col in bulknew_tv.columns if col not in colist_drop]]

    # gkg daily 데이터 전체 컬럼 기준 업데이트
    tv_daily = bulknew_tv.sort_index(ascending=True)

    print(f'update data (TV): {tv_daily.shape}')
    
    ###########################################################################################################################
    ###########################################################################################################################
    ###########################################################################################################################
    # GDELT TV 파일 저장
    # bulk & update 파일명 생성
    print(f'Exporting {file_update_tv}')
    print(f'update data (GKG): {tv_daily.shape}')
    tv_daily.to_csv(file_update_tv)
    print(tv_daily.iloc[:2, :2])
    

#######################################################################################################
# ### 03. crawler_EIA : EIA Data Crawling
# ##### 03-1. crawler_EIA_request : eia의 DB connect을 통한 데이터 Crawling
# ##### 03-2. crawler_EIA_SaveData : eia의 일/주/월/분기별 데이터 Crawling 후 저장
# ######################################################################################################
# ##### 03-1. crawl_EIA_request : eia의 DB connect을 통한 데이터 Crawling
def crawler_EIA_request(id_list, org_name_list):
    # Crawler 설정
    key = ['672e3d7c981e131abaa94252bd881b7a', 
       'YD00Admc2JdnzcCfjhcRzUF9fZzLxQuMz1EkJo9F',
       'BnYsDTel29g9udO8DiWUzKBYF4xfyjn14bnPFqhe',
       '2smveG4CYUAsXQyYaYe6rCCRWVTgoipKq1FjrpS4',
       'PzUYgHcuFgir35OUMIqe2igHU7ItGkh2JYjlZRxw',
       'rxosyaSqM8cQpn7S4PX6y35Tv4i5ex8P6veEPckN']
    
    api = eia_api.API(key)
    
    df_series = pd.DataFrame()
    error_list = []
    
    i = 0
    
    for series_id, _id in zip(id_list, org_name_list):

        error_cnt = 0

        while error_cnt < 10:
            flag = 0
            series_id = series_id.replace('$', '_')
            try:
                id_search = api.data_by_series(series=series_id)
            except Exception as err:
                dlp.logger.info(f'api.data_by_series(series={series_id}): {err}')
                error_cnt += 1
                time.sleep(0.1)
                flag = 1
                
            if flag != 1 :
                try:
                    search_df = pd.DataFrame.from_dict(id_search).reset_index()
                    search_df.columns = ['Date', _id+'_VALUE']
                    search_df['Date'] = search_df['Date'].apply(lambda d : d[0:4]+'-'+d[5:7]+'-'+d[7:9])
                    #df_series.append(search_df)
                    if len(df_series) == 0:
                        df_series = search_df
                    else:
                        df_series = pd.merge(df_series, search_df, on='Date', how='outer')


                    print('VAR_NAME : ', series_id, ' success')
                    print(error_cnt)
                    error_cnt = 10
                    
                except Exception as err:
                    dlp.logger.info(f'VAR_NAME : {series_id} - {err}')
                    dlp.logger.info(f'Error detail : {id_search}')
                    error_cnt += 1
                    dlp.logger.info(error_cnt)
                    time.sleep(0.1)
                    error_list.append(_id)
                
    return df_series, error_list

#######################################################################################################
# ##### 03-2. crawl_EIA_SaveData : eia의 일/주/월/분기별 데이터 Crawling 후 저장
def crawler_EIA_SaveData(fromyyyymmdd=None, toyyyymmdd=None):
    '''
    fromyyyymmdd:str, yyyy-mm-dd 가지고 올 데이터의 처음 시점
    toyyyymmdd:str, yyyy-mm-dd 가지고 올 데이터의 마지막 시점
    '''    
    TODAY = datetime.today().strftime("%Y-%m-%d")
    
    if fromyyyymmdd == None: # 지정되지 않은 경우 10일 전 날짜로 설정
        fromyyyymmdd = (datetime.today()- timedelta(days=10)).strftime("%Y-%m-%d")
    if toyyyymmdd == None: # 지정되지 않은 경우 오늘 날짜로 설정
        toyyyymmdd = TODAY

    # 메타 데이터 불러오기(CRACK, KOREX에서 사용하는 VAR_META만 추출)
    dbo = DBOpenCrack.DBOpenCrack(False, 'RECENT')
    meta = dbo.select_from_var_meta()
    meta = meta[(meta.USE_CRACK == 1)|(meta.USE_KOREX == 1)]

    #EIA 변수 필터링
    meta_eia=meta[meta['SRC1']=='EIA']

    # CYCLE
    cycle_list = ['D', 'W', 'M', 'Q']

    # 저장 경로 설정
    path_export = dlp.dataset_paths['BULKDATA']+'/data/COMMON/'
#     path_export = dlp.dataset_paths['BULKDATA']+'/data/TEST/COMMON/' ## TEST용

    for cycle in cycle_list:
        df = meta_eia[meta_eia['SRC2']==cycle].copy()
        
#         df = df.head(10) ## TEST용 
        print(f'==================== {cycle}: The number of df is {len(df)} ====================')

        try:
            id_list, org_name_list = df.VAR_NAME_SEARCH, df.VAR_NAME
            df_result, error_list = crawler_EIA_request(id_list, org_name_list)
            df_result = df_result.sort_values(by='Date', ignore_index=True)
            error_var_colname = [var+'_VALUE' for var in error_list]
            for colname in error_var_colname:
                df_result[colname] = [np.nan]*len(df_result)

            if cycle == 'W':
                pass
            elif cycle == 'M':
                df_result['Date'] = df_result['Date'].apply(lambda d : d[0:4]+'-'+d[5:7]+'-15')
                idx_bdate = [x if pd.to_datetime(x).weekday() < 5 \
                             else (pd.to_datetime(x)+BDay(round(pd.to_datetime(x).weekday() - 6))).strftime('%Y-%m-%d') \
                             for x in df_result.Date]
                df_result.Date = idx_bdate
            elif cycle == 'D':
                pass
            elif cycle == 'Q':
                df_result['Date'] = df_result['Date'].apply(lambda d: d[0:4]+'-'+str((int(d[6])-1)*3+1)+'-01' if len(str((int(d[6])-1)*3+1))>1 \
                                                           else d[0:4]+'-0'+str((int(d[6])-1)*3+1)+'-01')
                print(df_result.Date.min())
                print(df_result.Date.max())

            if cycle == 'Q':
                fromyyyymmdd_Q = (pd.to_datetime(fromyyyymmdd) - relativedelta(days=180)).strftime('%F')
                print(f'EIA_Q : {fromyyyymmdd_Q} ~ {TODAY}')
                print(df_result.shape)
                df_result = df_result[(df_result.Date>=fromyyyymmdd_Q) & (df_result.Date<=TODAY)].reset_index()[df_result.columns]
                print(df_result.shape)
            else:
                df_result = df_result[(df_result.Date>=fromyyyymmdd) & (df_result.Date<=TODAY)].reset_index()[df_result.columns]   

            file_name = f'{path_export}v{TODAY}/UPDATE/UPDATE_EIA_{cycle}_v{TODAY}.csv'
            df_result.to_csv(file_name,  encoding='utf-8-sig', index=False)

        except Exception as err:
            print(err)

#######################################################################################################
# ### 04. crawler_fred : FRED Data Crawling
# ##### 04-1. make_df_template : 공통 함수 설정
# ##### 04-2. crawler_FRED_scrapying : FRED 스크래핑 함수
# ##### 04-3. crawler_FRED_save_scrapying_data_by_cycle : FRED 데이터 cycle 별 Scrapying
# ##### 04-4. crawler_FRED_SaveData : FRED 스크래핑 데이터 저장
# ######################################################################################################
# ##### 04-1. make_df_template : 공통 함수 설정
def make_df_template(col_name = 'tmp_col', from_yyyymmdd = '20100101', to_yyyymmdd = date_maker('%Y%m%d', 0)):
    date_lst = pd.date_range(start = from_yyyymmdd, end = to_yyyymmdd, freq='D')
    date_lst = [datetime.strftime(date, '%Y-%m-%d') for date in date_lst]

    df_template = pd.DataFrame(
        [['']],
        index = date_lst,
        columns = [col_name]
    )
    
    return df_template

#######################################################################################################
# ##### 04-2. crawler_FRED_scrapying : FRED 스크래핑 함수
def crawler_FRED_scrapying(var_name, from_yyyymmdd, to_yyyymmdd):
    key = "108d84199bbacedcec1a4afced101796"
    date_lst = pd.date_range(start = from_yyyymmdd, end = to_yyyymmdd, freq='D')
    date_lst = [datetime.strftime(date, '%Y-%m-%d') for date in date_lst]
    date_lst.append('DATE')
    
    from_yyyymmdd = date_format_change(from_yyyymmdd, '%Y%m%d', '%Y-%m-%d')
    to_yyyymmdd = date_format_change(to_yyyymmdd, '%Y%m%d', '%Y-%m-%d')
    
    url_data = "https://api.stlouisfed.org/fred/series/observations?series_id={}&observation_start={}&observation_end={}&api_key={}&file_type=json"
    

#     while error_cnt<10:
    try:
        search = requests.get(url_data.format(var_name, from_yyyymmdd, to_yyyymmdd, key))
        res_json = search.json().get('observations')
        
        if len(res_json)==0:
            print(f"{var_name} empty")
            return make_df_template(f'{var_name}_value', from_yyyymmdd, to_yyyymmdd), 'N'


        data_lst = []
        for obs in res_json:
            date = obs['date']
            value = obs['value']
            if date in date_lst:
                if value ==".":
                    value =""
                data_lst.append([date, value])
        df = pd.DataFrame(data_lst, columns=['Date', f'FRED&{var_name}_value'.upper()]).set_index('Date')
        df = df.fillna('')

 
    except Exception as err:
        print(f"{var_name} error: {err}")
        return make_df_template(f'{var_name}_value', from_yyyymmdd, to_yyyymmdd), 'N'
            

        
    return df, 'Y'


def crawler_FRED_scrapying_old(var_name, from_yyyymmdd, to_yyyymmdd):
    url = f'https://fred.stlouisfed.org/data/{var_name}.txt'
    error_cnt = 0
    flag = False
#     while error_cnt<10:
    try:
        res = return_response('get', url, return_headers())

        res_list = res.text.split('\r\n')

        date_lst = pd.date_range(start = from_yyyymmdd, end = to_yyyymmdd, freq='D')
        date_lst = [datetime.strftime(date, '%Y-%m-%d') for date in date_lst]
        date_lst.append('DATE')
## return ㄴㄴ
#             if res_list[0] == '' or res_list[0] == '<!DOCTYPE html>':
#                 return make_df_template(f'{var_name}_value', from_yyyymmdd, to_yyyymmdd), 'N'

        str_date_pos = 0
        for r in res_list:
            if r[:4] ==  'DATE':
                break
            str_date_pos += 1

        data_lst = []
        for date_value in res_list[str_date_pos:-1]:
            date, value = date_value.split()
            if date in date_lst:
                if value == '.':
                    value = ''
                data_lst.append([date, value])

        df = pd.DataFrame(data_lst[1:], columns = data_lst[0]).rename(
            columns = {'DATE': 'Date', 'VALUE': f'FRED${var_name}_value'.upper()}).set_index('Date')
        df = df.fillna('')

        error_cnt = 10
        flag = True
    except Exception as err:
        error_cnt += 1
        print(var_name , err, error_cnt)
            
    if flag != True :
        df = pd.DataFrame()

        date_lst = pd.date_range(start = from_yyyymmdd, end = to_yyyymmdd, freq='D')
        date_lst = [datetime.strftime(date, '%Y-%m-%d') for date in date_lst]

        df['Date'] = date_lst
        df[f'{var_name}_value'] = ['']*len(df)

        df = df.set_index('Date')
        
    return df, 'Y'

#######################################################################################################
# ##### 04-3. crawler_FRED_save_scrapying_data_by_cycle : FRED 데이터 cycle 별 Scrapying
def crawler_FRED_save_scrapying_data_by_cycle(cycle, fred_var_name_lst, from_yyyymmdd, to_yyyymmdd):
    
    df = pd.DataFrame()
    res_lst = []

    for i in range(1, len(fred_var_name_lst)+1):
        var_name = fred_var_name_lst[i-1]
        tmp_df, res_flag = crawler_FRED_scrapying(var_name, from_yyyymmdd, to_yyyymmdd)
        
        tmp_lst = []
        tmp_lst.append(f'{i:0>4}')
        tmp_lst.append(res_flag)
        tmp_lst.append(var_name)
        res_lst.append(tmp_lst)

        if i % 1000:
            print(f'{i:0>4} {res_flag} {var_name}')
        
        df = pd.concat([df, tmp_df], axis=1)#.sort_index()
        
    df_res = pd.DataFrame(res_lst, columns = ['idx', 'res_flag', 'var_name'])
    df_res['cycle'] = cycle

    df = df.sort_index()
    
    df_join = pd.merge(left = make_df_template('tmp_col', from_yyyymmdd, to_yyyymmdd), right = df, left_index = True, right_index = True, how = "left")
    df_join = df_join[df_join.columns[1:]]
    df_join.index.names = ['Date']
    df_join = df_join.reset_index()
    
    return df_res, df_join

#######################################################################################################
# ##### 04-4. crawler_FRED_SaveData : FRED 스크래핑 데이터 저장
def crawler_FRED_SaveData(fromyyyymmdd=None, toyyyymmdd=None):
    '''
    fromyyyymmdd: str, yyyy-mm-dd
    toyyyymmdd: str, yyyy-mm-dd
    '''
    TODAY = toyyyymmdd
    
    if fromyyyymmdd == None: # 지정되지 않은 경우 10일 전 날짜로 설정
        from_yyyymmdd = (datetime.today()- timedelta(days=10)).strftime("%Y-%m-%d")
    else: from_yyyymmdd = fromyyyymmdd.replace('-', '')
    if toyyyymmdd == None: # 지정되지 않은 경우 오늘 날짜로 설정
        to_yyyymmdd = TODAY
    else: to_yyyymmdd = toyyyymmdd.replace('-', '')
    
    # FRED 메타 데이터 불러오기(CRACK, KOREX에서 사용하는 VAR_META만 추출)
    dbo = DBOpenCrack.DBOpenCrack(False, 'RECENT')
    meta = dbo.select_from_var_meta()
    meta = meta[(meta.USE_CRACK == 1)|(meta.USE_KOREX == 1)]
    meta_df_crack_fred = meta[meta.SRC1=='FRED'].reset_index()[meta.columns]
    
    # CYCLE
    #cycle_list = ['D', 'W', 'Q', 'M']
    cycle_list = ['M']
    

    # 저장 경로 설정
    path_export = dlp.dataset_paths['BULKDATA']+'/data/COMMON/'
    #path_export = dlp.dataset_paths['BULKDATA']+'/data/TEST/COMMON/' ## TEST용
    
    fred_var_name_lst_by_cycle = []
    for cycle in cycle_list:
        fred_var_name_lst_by_cycle.append([cycle, list(meta_df_crack_fred[(meta_df_crack_fred['SRC2'] == cycle)]['VAR_NAME_SEARCH']), list(meta_df_crack_fred[(meta_df_crack_fred['SRC2'] == cycle)]['VAR_NAME'])])
        #fred_var_name_lst_by_cycle.append([cycle, list(meta_df_crack_fred[(meta_df_crack_fred['VAR_NAME_SEARCH'] == 'A041RC1')]['VAR_NAME_SEARCH']),list(meta_df_crack_fred[(meta_df_crack_fred['VAR_NAME_SEARCH'] == 'A041RC1')]['VAR_NAME'])]) ## Test용
   
               
    res_flag_df = pd.DataFrame()
    for cycle, fred_var_name_lst, col_name_lst in fred_var_name_lst_by_cycle:
        print(print(f'==================== {cycle}: The number of df is {len(fred_var_name_lst)} ===================='))
        if cycle == 'Q':
            from_yyyymmdd_Q = (pd.to_datetime(from_yyyymmdd) - relativedelta(days=90)).strftime('%Y%m%d')
            tmp_res_flag_df, tmp_df_join = crawler_FRED_save_scrapying_data_by_cycle(cycle, fred_var_name_lst, from_yyyymmdd_Q, to_yyyymmdd)
        else:
            tmp_res_flag_df, tmp_df_join = crawler_FRED_save_scrapying_data_by_cycle(cycle, fred_var_name_lst, from_yyyymmdd, to_yyyymmdd)
        res_flag_df = pd.concat([res_flag_df, tmp_res_flag_df])

        flag_file_name = f'{path_export}v{TODAY}/UPDATE/CHECK/TEST_FLAG_FRED_{cycle}_v{TODAY}.csv'
        res_flag_df.to_csv(flag_file_name,  encoding='utf-8-sig', index=False)
        
        file_name = f'{path_export}v{TODAY}/UPDATE/TEST_UPDATE_FRED_{cycle}_v{TODAY}.csv'
        print(file_name, tmp_df_join.shape)
        tmp_df_join.columns = ['Date'] + list(map(lambda x: x + '_VALUE', col_name_lst))
        tmp_df_join.to_csv(file_name,  encoding='utf-8-sig', index=False)


        
        
        
        
#######################################################################################################
# ### 05. update_target_crack_brent : Update Target
# #### 05-1. calc_missing_date : 
# #### 05-2. calc_chgrat : 
# #### 05-3. update_target_crack_brent : 
# ######################################################################################################
# ######################################################################################################
# ##### 05-1. calc_missing_date : 
# def calc_missing_date(DATAFRAME): 

#     today = datetime.today().strftime('%F')
    
#     missing_date = pd.date_range(start=DATAFRAME.DATE.min(), end=today, freq='b').strftime('%F')
#     missing_date = list(set(missing_date).difference(DATAFRAME.DATE.unique()))
#     missing_date.sort()
#     return missing_date

def calc_chgrat(ORG_DATA, NEW_DATA, TARGET):

    update_date = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    if TARGET == 'CRACK':
        NEW_DATA.columns = ['DATE', 'CRACK_VAL']
    elif TARGET == 'BRENT':
        NEW_DATA.columns = ['DATE', 'BRENT_VAL']
    
    lst_date = NEW_DATA.DATE.tolist()
    db_concat = pd.concat([ORG_DATA, NEW_DATA], axis=0).drop_duplicates('DATE', keep='last').sort_values(by='DATE').set_index('DATE')

    if TARGET == 'CRACK':
        col_crack = NEW_DATA.columns[-1]
        export_crack = db_concat[[col_crack]].copy().reset_index()#.rename(columns={'Date': 'DATE', col_crack: 'CRACK_VAL'})
        target_var = 'CRACK_VAL'
        target = 'CRACK'        
#         print(export_crack)
        for shift_len in range(10, 80, 10):
            export_crack[f'{target}_CHGVAL{shift_len}'] = export_crack[target_var] - export_crack[target_var].shift(shift_len)
            
            export_crack[f'{target}_CHGRAT{shift_len}'] = export_crack[f'{target}_CHGVAL{shift_len}'] / abs(export_crack[target_var].shift(shift_len)).apply(lambda x:x+1 if x ==0 else x)
            export_crack.drop([f'{target}_CHGVAL{shift_len}'], axis=1, inplace=True)
            export_crack[f'{target}_CHGRAT{shift_len}'].fillna(method='bfill', inplace=True)
            del shift_len
        export_crack['UPDATE_DATE'] = update_date
        return export_crack[export_crack.DATE.isin(NEW_DATA.DATE)]
    elif TARGET == 'BRENT':
        col_brent = NEW_DATA.columns[-1]
        export_brent = db_concat[[col_brent]].copy().reset_index()#.rename(columns={'Date': 'DATE', col_brent: 'BRENT_VAL'})
        export_brent['UPDATE_DATE'] = update_date
        return export_brent[export_brent.DATE.isin(NEW_DATA.DATE)]

# def update_target_crack_brent_2(update=False, today__=datetime.today().strftime('%F')):
#     #########################################################################################################
#     path = dlp.dataset_paths['BULKDATA'] + '/data/'

#     dbo = DBOpenCrack.DBOpenCrack(update, 'RECENT')
#     target_crack = dbo.select_from_target_crack()
#     target_brent = dbo.select_from_target_brent()

#     use_cols1 = ['DATE', 'DAILY$NAPH$ASIA$NAPH$CRACK$DOLLARPERMT', 'DAILY$CRUDE$OIL$BRENT$DOLLARPERBBL']
#     use_cols2 = ['Date', 'Naphtha_Asia Naphtha Crack ($/MT)', 'Crude Oil _Brent ($/BBL)']
#     #########################################################################################################
#     # TARGET 테이블에서 missing_date 찾기
#     # missing_date = calc_missing_date(DATAFRAME=target_crack)
#     #########################################################################################################
#     # missing_date 기준, 파일 읽기
#     lst_path = sorted(glob(f'{path}CRACK/*/*/*'))
#     lst_path = [f for f in lst_path if 'UPDATE_INT_DAILY' in f]
#     lst_path = sorted(set(lst_path))
#     lst_path.sort()
#     lst_path = [l for l in lst_path if (l.split('_v')[-1].replace('.csv','') <= today__)]

#     # 20일전 데이터 업데이트
#     lst_path_ = lst_path[-20:]

#     df = pd.DataFrame()
#     for file in lst_path_:
#         temp = pd.read_csv(file).filter(items=use_cols1+use_cols2).rename(columns={'Date': 'DATE'}).set_index('DATE')
#         if temp.shape[1] != 0:
#             temp.columns = use_cols1[1:]
#             df = pd.concat([df, temp], axis=0)
#         else:
#             print(f'{file} error 발생 > 예외처리 pass')
#             pass  

#         del file, temp

#     df = df.reset_index()[df.reset_index().isnull().sum(axis=1) != 2].set_index('DATE').sort_index().drop_duplicates()

#     update_biz_range = pd.date_range(start=df.index.min(), end=datetime.today().strftime('%F'), freq='b').strftime('%F')

#     for dt in pd.date_range(start=df.index.min(), end=datetime.today().strftime('%F'), freq='b').strftime('%F'):
#         if dt not in df.index:
#             temp = pd.DataFrame({df.columns[0]: [np.nan], df.columns[1]: [np.nan]}, index=[dt])
#             df = pd.concat([df, temp], axis=0)
#             del temp
#         del dt

#     df.sort_index(inplace=True)
#     df.fillna(method='ffill', inplace=True)
#     df.index.name = 'DATE'
#     df.reset_index(inplace=True)
#     df = df[df.DATE.isin(update_biz_range)]

#     crack_update_range = target_crack[target_crack.DATE.isin(df.DATE)]
#     crack_update_range = pd.merge(df,crack_update_range,on='DATE',how='left')[['DATE','DAILY$NAPH$ASIA$NAPH$CRACK$DOLLARPERMT','CRACK_VAL']].set_index('DATE')

#     brent_update_range = target_brent[target_brent.DATE.isin(df.DATE)]
#     brent_update_range = pd.merge(df,brent_update_range,on='DATE',how='left')[['DATE','DAILY$CRUDE$OIL$BRENT$DOLLARPERBBL','BRENT_VAL']].set_index('DATE')


#     crack_ = (crack_update_range.iloc[:,0] - crack_update_range.iloc[:,1]).reset_index().rename(columns={0:'val_diff'})
#     brent_ = (brent_update_range.iloc[:,0] - brent_update_range.iloc[:,1]).reset_index().rename(columns={0:'val_diff'})

#     update_date_crack = crack_[crack_.val_diff != 0.0]
#     update_date_brent = brent_[brent_.val_diff != 0.0]

#     if len(update_date_crack) > 0:
#         print('crack_target_update')
#         df_crack = df[df.DATE.isin(update_date_crack.DATE)]
#         insert_crack = calc_chgrat(ORG_DATA=target_crack, NEW_DATA=df_crack[['DATE',use_cols1[1]]], TARGET='CRACK')
#         for dt in insert_crack.DATE:
#             temp = insert_crack[insert_crack.DATE == dt].copy()
#             print(temp.DATE.unique(), temp.shape)
#             dbo.update_target_crack(df=temp, DATE_START=dt, DATE_END=dt)

#     if len(update_date_brent) > 0:
#         print('brent_target_update')
#         df_brent = df[df.DATE.isin(update_date_brent.DATE)]
#         insert_brent = calc_chgrat(ORG_DATA=target_brent, NEW_DATA=df_brent[['DATE',use_cols1[2]]], TARGET='BRENT')
#         for dt in insert_brent.DATE:
#             temp = insert_brent[insert_brent.DATE == dt].copy()
#             print(temp.DATE.unique(), temp.shape)
#             dbo.update_target_brent(df=temp, DATE_START=dt, DATE_END=dt)
#             del dt, temp

def update_target_to_DB(target_type=None,update=False, today__=datetime.today().strftime('%F')):
    
    path = dlp.dataset_paths['BULKDATA'] + '/data/'
    if target_type == 'CRACK':
        dbo = DBOpenCrack.DBOpenCrack(update, 'RECENT')
        target_crack = dbo.select_from_target_crack()
        use_cols1 = ['Date', 'DAILY$CRACK']

        # 최근 20영업일 UPDATE 파일 호출하여 concat
        lst_path = sorted(glob(f'{path}CRACK/*/*/*'))
        lst_path = [f for f in lst_path if 'UPDATE_INT_DAILY' in f]
        lst_path = sorted(set(lst_path))
        lst_path.sort()
        lst_path = [l for l in lst_path if (l.split('_v')[-1].replace('.csv','') <= today__)]
        '''
        기존에는 Bday 기준 직전 20일 UPDATE 파일 호출하였지만,
        수집 정책이 1~2일치 record --> 전전월 1일부터 금일까지 record로 변경되어
        하루 분량의 파일만 활용하여 업데이트 하는 것으로 변경
        '''
#         lst_path_ = lst_path[-20:]
        lst_path_ = lst_path[-1:]
    
    elif target_type == 'BRENT':
        dbo = DBOpenCrack.DBOpenCrack(update, 'RECENT')
        target_brent = dbo.select_from_target_brent()
        use_cols1 = ['Date', 'DMPT$CRUDE$BRENT$DOLLARPERBBL']

        # 최근 20영업일 UPDATE 파일 호출하여 concat
        lst_path = sorted(glob(f'{path}CRACK/*/*/*'))
        lst_path = [f for f in lst_path if 'UPDATE_INT_DMPT' in f]
        lst_path = sorted(set(lst_path))
        lst_path.sort()
        lst_path = [l for l in lst_path if (l.split('_v')[-1].replace('.csv','') <= today__)]
#         lst_path_ = lst_path[-20:]
        lst_path_ = lst_path[-1:]

    else:
        print('target_type is not defined')
        exit()
        
    df = pd.DataFrame()
    for file in lst_path_:
        temp = pd.read_csv(file).filter(items=use_cols1).rename(columns={'Date': 'DATE'},errors='ignore').set_index('DATE')
        if temp.shape[1] != 0:
            temp.columns = use_cols1[1:]
            df = pd.concat([df, temp], axis=0)
        else:
            print(f'{file} error 발생 > 예외처리 pass')
            pass  

        del file, temp

    # 빈값 제외 후 중복 제거
    df = df.dropna().reset_index().drop_duplicates(subset='DATE',keep='last').set_index('DATE').sort_index()

    # business day 기준 데이터 필터링 (DB에는 biz day 타겟값만이 입력되어야 함.)
    update_biz_range = pd.date_range(start=df.index.min(), end=datetime.today().strftime('%F'), freq='b').strftime('%F')

    for dt in pd.date_range(start=df.index.min(), end=today__, freq='b').strftime('%F'):
        if dt not in df.index:
            temp = pd.DataFrame({df.columns[0]: [np.nan]}, index=[dt])
            df = pd.concat([df, temp], axis=0)
            del temp
        del dt

    df.sort_index(inplace=True)
    df.fillna(method='ffill', inplace=True)
    df.index.name = 'DATE'
    df.reset_index(inplace=True)
    df = df[df.DATE.isin(update_biz_range)]

    if target_type == 'CRACK':
        crack_update_range = target_crack[target_crack.DATE.isin(df.DATE)]
        crack_update_range = pd.merge(df,crack_update_range,on='DATE',how='left')[['DATE','DAILY$CRACK','CRACK_VAL']].set_index('DATE')
        crack_ = (crack_update_range.iloc[:,0] - crack_update_range.iloc[:,1]).reset_index().rename(columns={0:'val_diff'})

        update_date_crack = crack_[crack_.val_diff != 0.0]

        if len(update_date_crack) > 0:
            print('crack_target_update')

#             df_crack = df[df.DATE.isin(update_date_crack.DATE)]
            '''기존 : CRACK_VAL 기준 값 변경이 발생한 DATE에 대해서만 변화율 재산출'''
            '''변경 : CRACK_VAL 기준 값 변경이 발생한 최대 과거 일자부터 오늘까지 모두 변화율 재산출'''
            df_crack = df[df.DATE >= min(update_date_crack.DATE)]
            insert_crack = calc_chgrat(ORG_DATA=target_crack, NEW_DATA=df_crack[['DATE',use_cols1[1]]], TARGET='CRACK')
            '''타겟DB와 새로 산출한 변화율 df를 비교하여 CRACK_VAL 및 변화율 상 값이 변경된 날짜 리스트 생성'''
#             changed = (insert_crack.set_index('DATE').drop('UPDATE_DATE',axis=1) - target_crack[target_crack.DATE >= insert_crack.DATE.min()].set_index('DATE').drop('UPDATE_DATE',axis=1)).sum(axis=1).reset_index().rename(columns={0:'val_diff'})
#             changed_date_list = changed[changed.val_diff != 0].DATE
#             '''변화율 기준 값 변경이 일어난 경우도 DB에 업데이트'''
#             insert_crack = insert_crack[insert_crack.DATE.isin(changed_date_list)]
            for dt in insert_crack.DATE:
                temp = insert_crack[insert_crack.DATE == dt].copy()
            #     print(temp.DATE)
                print(temp.DATE.unique(), temp.shape)
                dbo.update_target_crack(df=temp, DATE_START=dt, DATE_END=dt)
                
    elif target_type == 'BRENT':
        brent_update_range = target_brent[target_brent.DATE.isin(df.DATE)]
        brent_update_range = pd.merge(df,brent_update_range,on='DATE',how='left')[['DATE','DMPT$CRUDE$BRENT$DOLLARPERBBL','BRENT_VAL']].set_index('DATE')
        brent_ = (brent_update_range.iloc[:,0] - brent_update_range.iloc[:,1]).reset_index().rename(columns={0:'val_diff'})
        
        update_date_brent = brent_[brent_.val_diff != 0.0]
        
        if len(update_date_brent) > 0:
            print('brent_target_update')
            df_brent = df[df.DATE.isin(update_date_brent.DATE)]
            insert_brent = calc_chgrat(ORG_DATA=target_brent, NEW_DATA=df_brent[['DATE',use_cols1[1]]], TARGET='BRENT')
            for dt in insert_brent.DATE:
                temp = insert_brent[insert_brent.DATE == dt].copy()
                print(temp.DATE.unique(), temp.shape)
                dbo.update_target_brent(df=temp, DATE_START=dt, DATE_END=dt)
# def update_target_to_DB(target_type=None,update=False, today__=datetime.today().strftime('%F')):
    
#     path = dlp.dataset_paths['BULKDATA'] + '/data/'
#     if target_type == 'CRACK':
#         dbo = DBOpenCrack.DBOpenCrack(update, 'RECENT')
#         target_crack = dbo.select_from_target_crack()
#         use_cols1 = ['Date', 'DAILY$CRACK']

#         # 최근 20영업일 UPDATE 파일 호출하여 concat
#         lst_path = sorted(glob(f'{path}CRACK/*/*/*'))
#         lst_path = [f for f in lst_path if 'UPDATE_INT_DAILY' in f]
#         lst_path = sorted(set(lst_path))
#         lst_path.sort()
#         lst_path = [l for l in lst_path if (l.split('_v')[-1].replace('.csv','') <= today__)]
#         lst_path_ = lst_path[-20:]
    
#     elif target_type == 'BRENT':
#         dbo = DBOpenCrack.DBOpenCrack(update, 'RECENT')
#         target_brent = dbo.select_from_target_brent()
#         use_cols1 = ['Date', 'DMPT$CRUDE$BRENT$DOLLARPERBBL']

#         # 최근 20영업일 UPDATE 파일 호출하여 concat
#         lst_path = sorted(glob(f'{path}CRACK/*/*/*'))
#         lst_path = [f for f in lst_path if 'UPDATE_INT_DMPT' in f]
#         lst_path = sorted(set(lst_path))
#         lst_path.sort()
#         lst_path = [l for l in lst_path if (l.split('_v')[-1].replace('.csv','') <= today__)]
#         lst_path_ = lst_path[-20:]

#     else:
#         print('target_type is not defined')
#         exit()
        
#     df = pd.DataFrame()
#     for file in lst_path_:
#         temp = pd.read_csv(file).filter(items=use_cols1).rename(columns={'Date': 'DATE'},errors='ignore').set_index('DATE')
#         if temp.shape[1] != 0:
#             temp.columns = use_cols1[1:]
#             df = pd.concat([df, temp], axis=0)
#         else:
#             print(f'{file} error 발생 > 예외처리 pass')
#             pass  

#         del file, temp

#     # 빈값 제외 후 중복 제거
#     df = df.dropna().reset_index().drop_duplicates(subset='DATE',keep='last').set_index('DATE').sort_index()

#     # business day 기준 데이터 필터링 (DB에는 biz day 타겟값만이 입력되어야 함.)
#     update_biz_range = pd.date_range(start=df.index.min(), end=datetime.today().strftime('%F'), freq='b').strftime('%F')

#     for dt in pd.date_range(start=df.index.min(), end=today__, freq='b').strftime('%F'):
#         if dt not in df.index:
#             temp = pd.DataFrame({df.columns[0]: [np.nan]}, index=[dt])
#             df = pd.concat([df, temp], axis=0)
#             del temp
#         del dt

#     df.sort_index(inplace=True)
#     df.fillna(method='ffill', inplace=True)
#     df.index.name = 'DATE'
#     df.reset_index(inplace=True)
#     df = df[df.DATE.isin(update_biz_range)]

#     if target_type == 'CRACK':
#         crack_update_range = target_crack[target_crack.DATE.isin(df.DATE)]
#         crack_update_range = pd.merge(df,crack_update_range,on='DATE',how='left')[['DATE','DAILY$CRACK','CRACK_VAL']].set_index('DATE')
#         crack_ = (crack_update_range.iloc[:,0] - crack_update_range.iloc[:,1]).reset_index().rename(columns={0:'val_diff'})

#         update_date_crack = crack_[crack_.val_diff != 0.0]

#         if len(update_date_crack) > 0:
#             print('crack_target_update')
#             df_crack = df[df.DATE.isin(update_date_crack.DATE)]
#             insert_crack = calc_chgrat(ORG_DATA=target_crack, NEW_DATA=df_crack[['DATE',use_cols1[1]]], TARGET='CRACK')
#             for dt in insert_crack.DATE:
#                 temp = insert_crack[insert_crack.DATE == dt].copy()
#                 print(temp.DATE.unique(), temp.shape)
#                 dbo.update_target_crack(df=temp, DATE_START=dt, DATE_END=dt)
                
                
#     elif target_type == 'BRENT':
#         brent_update_range = target_brent[target_brent.DATE.isin(df.DATE)]
#         brent_update_range = pd.merge(df,brent_update_range,on='DATE',how='left')[['DATE','DMPT$CRUDE$BRENT$DOLLARPERBBL','BRENT_VAL']].set_index('DATE')
#         brent_ = (brent_update_range.iloc[:,0] - brent_update_range.iloc[:,1]).reset_index().rename(columns={0:'val_diff'})
        
#         update_date_brent = brent_[brent_.val_diff != 0.0]
        
#         if len(update_date_brent) > 0:
#             print('brent_target_update')
#             df_brent = df[df.DATE.isin(update_date_brent.DATE)]
#             insert_brent = calc_chgrat(ORG_DATA=target_brent, NEW_DATA=df_brent[['DATE',use_cols1[1]]], TARGET='BRENT')
#             for dt in insert_brent.DATE:
#                 temp = insert_brent[insert_brent.DATE == dt].copy()
#                 print(temp.DATE.unique(), temp.shape)
#                 dbo.update_target_brent(df=temp, DATE_START=dt, DATE_END=dt)
#######################################################################################################
# ### 06. load_crawler : Crawler BULK Data Copy(EIA, FRED, INV, GDELT, INT) 
# ######################################################################################################
def load_crawler(TODAY=datetime.today().strftime("%Y-%m-%d")):
    DS_PATH_VAR = dlp.dataset_paths['BULKDATA']
    ROOT_PATH = DS_PATH_VAR + f'/data/'
#     ROOT_PATH = DS_PATH_VAR + f'/data/TEST/' ## TEST용

    crawler_src_lst = ['GDELT_GKG','GDELT_TV',
                       'EIA_D','EIA_W', 'EIA_Q','EIA_M',
                       'FRED_D','FRED_W','FRED_M', 'FRED_Q',
                       'INV_BONDS','INV_CERTIFICATES','INV_COMMODITIES','INV_CURRENCIES',
                       'INV_ETFS','INV_FUNDS','INV_FXFUTURES','INV_INDICES','INV_STOCKS',
                       'INT_DMPT','INT_DAILY']

    for crawler_src_name in crawler_src_lst:
        if crawler_src_name in ['INT_DMPT','INT_DAILY']:
            FOLDER = 'CRACK'
        else:
            FOLDER = 'COMMON'        

        crawler_file_lst = glob(ROOT_PATH+f'{FOLDER}/*/BULK/BULK_{crawler_src_name}*')
#         crawler_file_lst = glob(DS_PATH_VAR + f'/data/{FOLDER}/*/BULK/BULK_{crawler_src_name}*')  ## TEST용

        crawler_file_name = sorted(list(filter(lambda x: x.split('/')[5].replace('v','') < TODAY, crawler_file_lst)))[-1]
#         crawler_file_name = sorted(list(filter(lambda x: x.split('/')[6].replace('v','') < TODAY, crawler_file_lst)))[-1]  ## TEST용
        
        print(f'> 이전 BULK : {crawler_file_name}')
        temp = pd.read_csv(crawler_file_name)

        VAR_VER = 'v'+TODAY

        save_bulk_file_name = os.path.join(ROOT_PATH, FOLDER, VAR_VER, 'BULK')
        bulk_file_name = '_'.join(crawler_file_name.split('/')[-1].split('_')[1:-1])
        print(f'> 이후 BULK : {save_bulk_file_name}/BULK_{bulk_file_name}_{VAR_VER}.csv')
        temp.to_csv(f'{save_bulk_file_name}/BULK_{bulk_file_name}_{VAR_VER}.csv', encoding='utf-8-sig', index=False)

        print(f"> {bulk_file_name} BULK 저장 완료")

#######################################################################################################
# ### 07. load_rpa : RPA Data(MarketView, SHIP, PIRA) 
# ######################################################################################################
def load_rpa(TODAY=datetime.today().strftime("%Y-%m-%d")):
    DS_PATH_VAR = dlp.dataset_paths['BULKDATA']
    ROOT_PATH = DS_PATH_VAR + f'/data/'
#     ROOT_PATH = DS_PATH_VAR + f'/data/TEST/' ## TEST용

    rpa_file_lst = ['MV_D','MV_M','PIRA_M','SHIP_D']

    for rpa_file_name in rpa_file_lst:
        if rpa_file_name == 'MV_D' or rpa_file_name == 'MV_M':
            FOLDER = 'COMMON'
            src1 = rpa_file_name.split('_')[0]
            src2 = rpa_file_name.split('_')[-1]
        else:
            FOLDER = 'CRACK'
            src1 = rpa_file_name.split('_')[0]
            src2 = rpa_file_name.split('_')[-1]

        rpa_path_bulk = os.path.join(ROOT_PATH,FOLDER)
        rpa_file = sorted(glob(f'{rpa_path_bulk}/*/BULK/BULK_{rpa_file_name}*'))

        rpa_file_latest = sorted(list(filter(lambda x: x.split('/')[5].replace('v','') < TODAY, rpa_file)))[-1]
#         rpa_file_latest = sorted(list(filter(lambda x: x.split('/')[6].replace('v','') < TODAY, rpa_file)))[-1] ## TEST용
        print(f"> {rpa_file_latest}")
        
        print(f'> 이전 BULK : {rpa_file_latest}')
        temp = pd.read_csv(rpa_file_latest)

        VAR_VER = 'v'+TODAY

        save_bulk_file_name = os.path.join(ROOT_PATH, FOLDER, VAR_VER, 'BULK')
        print(f'> {save_bulk_file_name}/BULK_{rpa_file_name}_{VAR_VER}.csv')
        temp.to_csv(f'{save_bulk_file_name}/BULK_{rpa_file_name.replace("_FUTURE_","_")}_{VAR_VER}.csv', encoding='utf-8-sig', index=False)
        print(f'> 이후 BULK : {save_bulk_file_name}/BULK_{rpa_file_name.replace("_FUTURE_","_")}_{VAR_VER}.csv')

        print(f"> {rpa_file_name} BULK 저장 완료")

        rpa_path = dlp.dataset_paths['RPA'] + f'/data/'

        if rpa_file_name == 'MV_D' or rpa_file_name == 'MV_M':
            rpa_file_name_for = rpa_file_name.replace('MV_','MV_FUTURE_')
        elif rpa_file_name == 'PIRA_M' :
            rpa_file_name_for = 'PIRA_ENERGY'
        elif rpa_file_name == 'SHIP_D' :
            rpa_file_name_for = rpa_file_name            

        rpa_file_update = glob(f'{rpa_path}UPDATE_RAW_{rpa_file_name_for}_v*.csv')
        rpa_min_date = (pd.to_datetime(TODAY) - BDay(1)).strftime('%F')
        
        rpa_file_update = sorted(list(filter(lambda x: x.split('_')[-1].split('.')[0].replace('v','') >= rpa_min_date and x.split('_')[-1].split('.')[0].replace('v','') <= TODAY, rpa_file_update)))
        
        save_update_file_name = os.path.join(ROOT_PATH, FOLDER, VAR_VER, 'UPDATE')
        print(len(rpa_file_update))
        if len(rpa_file_update) != 0:
            temp_update = []
            
            for rpa_file_update_name in rpa_file_update:
                print(f"> {rpa_file_update_name}")
                update_data = pd.read_csv(rpa_file_update_name)
                update_data = update_data[update_data['Date']<=TODAY]
                temp_update.append(update_data)
                
            if len(temp_update) > 1:                
                temp_update = bulk_update_merge(temp_update[0], temp_update[1], TODAY)
                temp_update.sort_values('Date', inplace=True)
            else:
                temp_update = temp_update[0]

            ## INTERNAL Column name Change
            dbo = DBOpenCrack.DBOpenCrack(False, 'RECENT')
            var_meta = dbo.select_from_var_meta()
            var_meta = var_meta[(var_meta.SRC1 == src1) & (var_meta.SRC2 == src2)]

            if FOLDER == 'COMMON':
                var_meta = var_meta[(var_meta.USE_CRACK == 1)|(var_meta.USE_KOREX == 1)]
            elif FOLDER == 'CRACK':
                var_meta = var_meta[(var_meta.USE_CRACK == 1)]

            temp_update = filter_meta(src1=src1, src2=src2, df=temp_update)

            temp_update.to_csv(f'{save_update_file_name}/UPDATE_{rpa_file_name}_{VAR_VER}.csv', encoding='utf-8-sig', index=False)
            print(f"> {rpa_file_name} UPDATE 저장 완료")
        else:
            print(f"> {rpa_file_name} UPDATE 없음")
            pass

#######################################################################################################
# ### 08. convert_crack_to_mopj : Internal Data(Balance, DMPT, DAILY)
# ######################################################################################################
def convert_crack_to_mopj(file_name, source):
    '''
    기능) CRACK/MOPJ 변수 맞게 변경
          - 가격예측_원장 > CRACK → MOPJ 변수 변경 후 업로드
          - 납사_원장 > CRACK → MOPJ 변수 변경 후 업로드
    
    '''
    dbo = DBOpenCrack.DBOpenCrack(False, 'RECENT')
    var_meta = dbo.select_from_var_meta()
    var_int = var_meta[var_meta.USE_MOPJ == 1].copy()
    var_int = var_int[var_int.SRC1 == 'INT']
    
    cols = []
    dict_var = {}
#     dict_var.update(dict(zip(var_int.VAR_NAME, var_int.MOPJ_COLS)))
#     cols = var_int.MOPJ_COLS.tolist()
    if source == 'DAILY':
        dict_var.update(dict(zip(var_int.VAR_NAME, var_int.MOPJ_COLS)))
        cols = var_int.MOPJ_COLS.tolist()
    elif source == 'DMPT':
        dict_var.update(dict(zip(var_int.MOPJ_COLS, var_int.VAR_NAME)))
        cols = var_int.VAR_NAME.tolist()

    raw_data = pd.read_csv(file_name).set_index('Date')
    df = raw_data.rename(columns=dict_var)

    return raw_data.reset_index(), df.filter(cols).reset_index()

#######################################################################################################
# ### 09. filter_meta : 원천에 대한 필요 데이터의 meta filtering용으로 사용
# ######################################################################################################
def filter_meta(src1=None, src2=None, df=None):
    print(f'filter_meta params : src1={src1} & src2={src2}..')
    # {'GDELT_GKG_D': 'GDELT_GKG', 'GDELT_TV_D': 'GDELT_TV'}
    if src2 == 'BOND':
        src2 = 'BONDS'
    if src2 == 'COMM':
        src2 = 'COMMODITIES'
    if src2 == 'FOREX':
        src2 = 'FXFUTURES'
    if src2 == 'STOCK':
        src2 = 'STOCKS'
    if src2 == 'CFI':
        src2 = 'D'
    if src2 == 'ENERGY':
        src2 = 'M'
    if src2 in ['MSCI','VIX']:
        src2 = 'INDICES'        
    print(f'>> Filtering meta src1={src1} & src2={src2}.. <<')
    
    # 1. var_meta 생성
    var_meta = dbo.select_from_var_meta()
    var_meta = var_meta[(var_meta.SRC1 == src1) & (var_meta.SRC2 == src2)]
    if src1 in ['INT', 'SHIP', 'PIRA']:
        var_meta = var_meta[var_meta.USE_CRACK == 1]
    if src1 in ['MV', 'EIA', 'FRED', 'INV', 'GDELT']:
        var_meta = var_meta[(var_meta.USE_KOREX == 1) | (var_meta.USE_CRACK == 1)]

    var_meta = var_meta['VAR_NAME'].drop_duplicates(keep='first')
    
    # 2. dataframe column 들을 var_meta 테이블에서 VAR_NAME 에 있는 변수명과 동일하게 변경.
    print(f'>>> df shape before filtering meta: {df.shape}')

    df = df.drop([c for c in df.columns if 'Unnamed' in c], axis=1, errors='ignore').rename(columns={'DATE': 'Date'}).set_index('Date')
    df.columns = [c.upper() for c in df.columns]
    df.columns = [c.replace('=', '') for c in df.columns]
    df.columns = [c.replace('CHANGE PCT', 'CHANGE$PCT') for c in df.columns]
    if src1 == 'INT':
        df.columns = [f'{src2}${c}' if f'{src2}$' not in c else c for c in df.columns]
    else:
        if src1 == 'MV':
            pass
        else:
            df.columns = [f'{src1}${c}' if f'{src1}$' not in c else c for c in df.columns]
    df = df.reset_index()
    
    # 2. var_meta 에는 suffix 없는 경우가 있으므로,
    #    var_meta 에서 VAR_NAME 에 suffix 붙여서 df columns 필터링 실행.
    if src1 in ['EIA', 'FRED']:
        df = df.filter(items=['Date']+[c+'_VALUE' for c in var_meta.tolist()])
    elif src1 == 'INV':
        df = df.filter(items=['Date']+[c+'_'+suffix for c in var_meta for suffix in ['CHANGE$PCT', 'CLOSE', 'HIGH', 'LOW', 'OPEN', 'VOLUME']])
    elif src1 == 'GDELT' and src2 == 'GKG':
        df = df.filter(items=['Date']+[c+'_'+suffix for c in var_meta for suffix in ['ART', 'ARTVOL', 'TONE', 'POLARITY']])
    elif src1 == 'GDELT' and src2 == 'TV':
        df = df.filter(items=['Date']+[c+'_TVVOL' for c in var_meta.tolist()])        
    else:
        df = df.filter(items=['Date']+var_meta.tolist())
    print(f'>>> df shape after filtering meta: {df.shape}')
    
    try:
        # Date column 에 0 (integer) 아님, NULL 값 존재
        df = df[df.Date >= '2015-01-01']
        print(f'>>> df shape after applying (Date >= 2015-01-01): {df.shape}')
        return df
    except Exception as err:
        print(err)
        print('>>', df.Date.unique(), [type(c) for c in df.Date.unique()])
        return df

#######################################################################################################
# ### 10. multiprocessing_crawler : crawler에 대해 multiprocessing 하기 위한 함수
# ######################################################################################################
def multiprocessing_crawler(args_input):
    try:
        SRC1 = args_input['src1']
        today = args_input['TODAY']
        if SRC1 == 'FRED':
            FRED_crawler_fromyyyymmdd = (pd.to_datetime(today) - relativedelta(days=270)).strftime('%F')
            FRED_crawler_toyyyymmdd = today
            print(f">>> {SRC1} {FRED_crawler_fromyyyymmdd} ~ {FRED_crawler_toyyyymmdd}크롤링 시직!")
            crawler_FRED_SaveData(fromyyyymmdd=FRED_crawler_fromyyyymmdd, toyyyymmdd=FRED_crawler_toyyyymmdd)
            print(f">>> {SRC1} {FRED_crawler_fromyyyymmdd} ~ {FRED_crawler_toyyyymmdd}크롤링 완료!")
        elif SRC1 == 'EIA':
            EIA_crawler_fromyyyymmdd = (pd.to_datetime(today) - relativedelta(days=90)).strftime('%F')
            EIA_crawler_toyyyymmdd = today
            print(f">>> {SRC1} {EIA_crawler_fromyyyymmdd} ~ {EIA_crawler_toyyyymmdd}크롤링 시작!")
            crawler_EIA_SaveData(fromyyyymmdd=EIA_crawler_fromyyyymmdd, toyyyymmdd=EIA_crawler_toyyyymmdd)
            print(f">>> {SRC1} {EIA_crawler_fromyyyymmdd} ~ {EIA_crawler_toyyyymmdd}크롤링 완료!")
        elif SRC1 == 'GDELT':
            print(f">>> {SRC1} {today} 크롤링 완료!")
            crawler_GDELT(TODAY__= today)
            print(f">>> {SRC1} {today} 크롤링 완료!")
    except Exception as err:
        print(err)
        print(f'>> {SRC1} {today} 크롤링 실패!')

#######################################################################################################
# ### 11. update_func : bulk 데이터에 가장 최신 정보를 컬럼별로 insert 하기 위한 함수 
# ######################################################################################################
def update_func(df_b, df_u, lv_idx, i, kl = False):
    var_name = lv_idx.index[i]
    ld = lv_idx.values[i]
    upd = None
    if var_name in df_u.columns:
        if len(df_u[var_name].dropna()) == 0:
            prev = df_b[var_name][:]
        else:
            if ld != None and df_u[var_name].dropna().index.min() <= ld:
                index_date = list(df_u[var_name].dropna().index)
                ld_next_date = list(filter(lambda x: x >= ld, index_date))
                if len(ld_next_date) != 0:
                    ld_next_date = index_date.index(min(ld_next_date))
                else:
                    ld_next_date = 0
            else:
                ld_next_date = 0
            
            # 기존과 같이 수행될 경우 중간에 구멍난 데이터는 merge 되지 않음.
            # 전체 데이터를 가져와서 중간에 업데이트된 변수의 경우 갈아 끼울 수 있도록 진행 
            # dropna를 진행하니 원천에서 값을 일부러 비운 경우 반영이되지 않음. dropna 제거
            #upd = df_u[var_name].dropna().iloc[0:]
            upd = df_u[var_name].iloc[0:]
            #upd = df_u[var_name].dropna().iloc[ld_next_date:]
            ##################################################
            #upd = df_u[var_name][ld:]
            prev = df_b[var_name][:ld].dropna()
    else:
        upd = None
        prev = df_b[var_name][:].dropna()

    merge = pd.concat([prev, upd], axis = 0)
    if kl:
        merge = merge[~merge.index.duplicated(keep = 'first')]
    else:    
        merge = merge[~merge.index.duplicated(keep = 'last')]
    merge.dropna(inplace = True)

    merge.name = var_name
    
    return merge

#######################################################################################################
# ### 12. bulk_update_merge : bulk 데이터에 가장 최신 정보를 컬럼별로 insert 하기 위한 최종 함수
# ######################################################################################################
def bulk_update_merge(BULK, UPDATE, TODAY):
    df_b = BULK.copy()
    df_u = UPDATE.copy()

    df_u.set_index('Date', inplace = True)
    df_b.set_index('Date', inplace = True)

    df_u.sort_values('Date', inplace = True)
    df_b.sort_values('Date', inplace = True)

    df_b = df_b.loc[df_b.index < TODAY]
    # last_valid index의 기준이 되는 전일자의 UPDATE 파일이 정상이 아닐 경우 오늘의 업데이트 파일을 UPDATE 파일로 return (2023-01-13)
    if df_b.shape[0] == 0:
        BULK_UPDATE = df_u.reset_index()
    else:
        lv_idx = df_b.apply(pd.Series.last_valid_index)
        lv_idx.name = 'last'

        idx = list(range(len(lv_idx)))
        tmp = list(map(lambda i : update_func(df_b, df_u, lv_idx, i), idx))

        date_index = pd.DataFrame({'Date': pd.date_range(BULK['Date'].min(), TODAY, freq='D')})
        date_index['Date'] = date_index['Date'].apply(lambda x: x.strftime("%Y-%m-%d"))

        tmp_total = []
        tmp_total.append(date_index)

        tmp_total = tmp_total + tmp

        BULK_UPDATE = reduce(lambda left,right: pd.merge(left,right, how = 'left',left_on = 'Date', right_index = True), tmp_total)
    
    return BULK_UPDATE



#######################################################################################################
# ### 13. check_crawling_src : 원천별 UPDATE 데이터의 정상 수집 여부 확인  (건수, 변수개수, 업데이트 주기 확인)
# ######################################################################################################
def check_crawling_src(UPDATE,FOLDER,today,src,update=True):

    
    # CHECK 경로 생성
    VAR_PATH = os.path.join(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/CHECK/') 

    if not os.path.exists(VAR_PATH):
        os.makedirs(VAR_PATH)

        print(f'Creating {VAR_PATH}')
    
    #log output text file 저장
    orig_stdout = sys.stdout
    f = open(f"{VAR_PATH}CHECK_{src}_v{today}.txt", 'w')
    sys.stdout = f

    if update:   # if update data exists
        try:
            print(f'==========================================================================')
            print('=== UPDATE 데이터 정상 수집 여부 확인 ======================================')
            crawl_fromyyyymmdd = UPDATE.Date.sort_values(ascending=True).iloc[0]
            crawl_toyyyymmdd = UPDATE.Date.sort_values(ascending=False).iloc[0]


            crawl_days = datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d") - datetime.strptime(crawl_fromyyyymmdd,"%Y-%m-%d"); crawl_days = crawl_days.days+1
            SRC1 = src.split('_')[0]; SRC2 = src.split('_')[1]
            print(f'{SRC1}_{SRC2} 확인')
            print(f'    [수집 기간] : {crawl_fromyyyymmdd} ~ {crawl_toyyyymmdd} ({crawl_days}일)')

            if SRC1 == 'FRED':
                FRED_crawler_toyyyymmdd = today
                #FRED_crawler_fromyyyymmdd = (pd.to_datetime(today) - relativedelta(days=90)).strftime('%F')
                daysdiff = datetime.strptime(FRED_crawler_toyyyymmdd,"%Y-%m-%d") - datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d"); daysdiff = daysdiff.days
                if SRC2 in ['D','W','M']:
                    if daysdiff < 1:
                        print(f'     >>>>> 정상 수집 완료')                 
                    elif daysdiff >= 1:
                        print(f'     >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집')  
                elif SRC2 == 'Q':
                    if daysdiff <= 91:
                        print(f'     >>>>> 정상 수집 완료')                            
                    elif daysdiff > 91:
                        print(f'     >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집')     


            elif SRC1 == 'EIA':
                #EIA_crawler_fromyyyymmdd = (pd.to_datetime(today) - relativedelta(days=30)).strftime('%F')
                EIA_crawler_toyyyymmdd = today
                daysdiff = datetime.strptime(EIA_crawler_toyyyymmdd,"%Y-%m-%d") - datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d"); daysdiff = daysdiff.days
                if SRC2 in ['D','W','M']:
                    if daysdiff <= 91:
                        print(f'     >>>>> 정상 수집 완료')                 
                    elif daysdiff > 91:
                        print(f'     >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집')  
                elif SRC2 == 'Q':
                    if daysdiff <= 271:
                        print(f'     >>>>> 정상 수집 완료')                            
                    elif daysdiff > 271:
                        print(f'     >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집')  


            elif (SRC1 == 'GDELT') & (SRC2 == 'GKG'):
                today_search = (pd.to_datetime(today) - timedelta(days=1)).strftime('%F')
                prev_day = (pd.to_datetime(today_search) - timedelta(days=6)).strftime('%F')
                start_date = pd.to_datetime(prev_day) 
                end_date = pd.to_datetime(today_search).strftime('%F') ## GKG 종료     
                daysdiff = datetime.strptime(end_date,"%Y-%m-%d") - datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d"); daysdiff = daysdiff.days
                if daysdiff != 0:
                    print(f'     >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집') 
                else: 
                    print(f'     >>>>> 정상 수집 완료')  


            elif (SRC1 == 'GDELT') & (SRC2 == 'TV'):
                today_search = (pd.to_datetime(today) - timedelta(days=1)).strftime('%F')
                prev_day = (pd.to_datetime(today_search) - timedelta(days=6)).strftime('%F')
                startdatetime = pd.to_datetime(prev_day) 
                enddatetime = pd.to_datetime(today_search)
                startdatetime = (startdatetime - timedelta(days=2)).strftime('%F') ## GDELT TV 시작
                enddatetime = (enddatetime - timedelta(days=2)).strftime('%F') ## GDELT TV 종료
                daysdiff = datetime.strptime(enddatetime,"%Y-%m-%d") - datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d"); daysdiff = daysdiff.days
                if daysdiff != 0:
                    print(f'     >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집') 
                else: 
                    print(f'     >>>>> 정상 수집 완료')          


            elif (SRC1 == 'MV') :
                daysdiff = datetime.strptime(today,"%Y-%m-%d") - datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d"); daysdiff = daysdiff.days

                if daysdiff > 2:
                    print(f'  >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집')  # business days 고려
                else: 
                    print(f'  >>>>> 정상 수집 완료')  


            elif (SRC1 == 'PIRA') :
                def diff_month(d1, d2):
                    return (d1.year - d2.year) * 12 + d1.month - d2.month
                daysdiff = diff_month(datetime.strptime(today,"%Y-%m-%d"), datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d"))

                if daysdiff > 1:
                    print(f'     >>>> !!! 확인 필요 !!! {daysdiff}개월치 데이터 미수집') 
                elif daysdiff <= 1: 
                    print(f'     >>>>> 정상 수집 완료')  


            elif (SRC1 == 'SHIP') :
                daysdiff = datetime.strptime(today,"%Y-%m-%d") - datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d"); daysdiff = daysdiff.days
                if daysdiff > 3:
                    print(f'     >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집')  # 한국해운협회 update 주기 고려
                elif daysdiff <= 3: 
                    print(f'     >>>>> 정상 수집 완료')  


            elif (SRC1 == 'INT') or (SRC1 == 'INV'):
                daysdiff = datetime.strptime(today,"%Y-%m-%d") - datetime.strptime(crawl_toyyyymmdd,"%Y-%m-%d"); daysdiff = daysdiff.days
                if daysdiff > 1:
                    print(f'     >>>> !!! 확인 필요 !!! {daysdiff}일치 데이터 미수집') 
                else:
                    print(f'     >>>>> 정상 수집 완료')      


            print(f'    [수집 건수] {UPDATE.shape[0]}건')
            print(f'    [수집 변수 개수] {UPDATE.iloc[:,1:].shape[1]}개')

        except NameError as e1:
            SRC1 = src.split('_')[0]; SRC2 = src.split('_')[1]
            print(f'{SRC1}_{SRC2} 확인')
            print(f'     >>>> !!! 에러 발생 !!! {e1}')

        except Exception as e2:
            SRC1 = src.split('_')[0]; SRC2 = src.split('_')[1]
            print(f'{SRC1}_{SRC2} 확인')
            if len(UPDATE) == 0:
                print(f'     >>>> !!! 확인 필요 !!! UPDATE 데이터 0건') 
            else:
                print(f'     >>>> !!! 에러 발생 !!! {e2}')
            
    else:  # if update data does not exist
        SRC1 = src.split('_')[0]; SRC2 = src.split('_')[1]
        print(f'{SRC1}_{SRC2} 확인')
        print(f'     >>>> !!! 확인 필요 !!! UPDATE 내역 없음')   
            
    sys.stdout = orig_stdout
    f.close()
            

#######################################################################################################
# ### 14. check_imp_var : 중요 변수 수집 결과 확인
# ######################################################################################################
def check_imp_var(today):
    
    raw_list = ['MV_M', 'MV_D',
                'GDELT_GKG_D', 'GDELT_TV_D',
                'EIA_D', 'EIA_W', 'EIA_Q', 'EIA_M',
                'FRED_D', 'FRED_W', 'FRED_M', 'FRED_Q',
                'INV_BONDS', 'INV_CERTIFICATES', 'INV_COMMODITIES', 'INV_CURRENCIES', 'INV_ETFS', 'INV_FUNDS', 'INV_FXFUTURES', 'INV_INDICES', 'INV_STOCKS',
                'PIRA_M', 'SHIP_D',
                'INT_DAILY', 'INT_DMPT'] 
    
    
    VAR_PATH = os.path.join(dlp.dataset_paths['BULKDATA']+f'/data/COMMON/v{today}/UPDATE/CHECK/') 

    if not os.path.exists(VAR_PATH):
        os.makedirs(VAR_PATH)

        print(f'Creating {VAR_PATH}')

    #log output text file 저장
    orig_stdout = sys.stdout
    f = open(f"{VAR_PATH}CHECK_IMPVARS_v{today}.txt", 'w')
    sys.stdout = f
    
    print(f'==========================================================================')
    print('=== 중요 변수 파일 불러오기 ================================================')
    versions = sorted(glob(dlp.dataset_paths['CRACK_SET']+f'/data/*'))
    latest_q = versions[-1]; latest_q_dt = latest_q.split('/')[-1].replace('v','')
    print(f'[중요 변수 폴더] \n {latest_q}')
    inf_files = glob(latest_q+f'/summary/top30_ratio*')   # informer
    dar_files = glob(latest_q+f'/summary/top30_CRACK*')  # dar
    print(f'[Informer 변수 파일] \n {inf_files}')
    print(f'[DeepAR 변수 파일] \n {dar_files}\n')


    # 중요변수 리스트 생성 (Informer / deepAR)
    print(f'==========================================================================')
    print('=== 중요 변수 리스트 생성 ==================================================')
    var_names_inf, var_names_dar = list(), list()

    for n, file in enumerate(inf_files):
        f1 = pd.read_csv(file, index_col = 0)
        f1 = f1[[col for col in f1.columns if 'Unnamed' not in col]].reset_index(drop=True)
        var_names_inf.extend(f1.Field.tolist())
        var_names_inf = list(set(var_names_inf))

        f2 = pd.read_csv(dar_files[n], index_col = 0)
        f2 = f2[[col for col in f2.columns if 'Unnamed' not in col]].reset_index(drop=True)
#         f2 = f2.sort_values(by='new_rank',ascending=True)[:30]
        var_names_dar.extend(f2.Field.tolist())
        var_names_dar = list(set(var_names_dar))

    print(f'[Informer 중요 변수 개수] \n{len(var_names_inf)}개')
    print(f'[DeepAR 중요 변수 개수] \n{len(var_names_dar)}개')
    var_names = list(set(var_names_dar + var_names_inf))  # 모델간 중복 변수 제거
    var_names = list(set([l.split('^')[0] for l in var_names]))   # 파생 변수 중복 제거
    print(f'[모델간 / 파생변수 중복 제거 후 최종 중요 변수 개수] \n{len(var_names)}개')
    print(f'\n!!! {len(var_names)}개 중요 변수 리스트 생성 완료 !!!\n')    

    df_imp = pd.DataFrame(index = pd.date_range(start = '2015-01-01', end = today, freq = 'b'))

    print(f'==========================================================================')
    print('=== 중요 변수 수집 결과 확인 ===============================================')    
    for n, src in enumerate(raw_list):

        # 중요변수 수집 결과 확인
        if src.split('_')[0] in ['EIA','FRED','GDELT','INV','MV']:
            FOLDER = 'COMMON'
        else:
            FOLDER = 'CRACK'

        BULK = pd.read_csv(dlp.dataset_paths['BULKDATA']+f"/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv")
        BULK.drop([c for c in BULK.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
        BULK.rename(columns={'DATE': 'Date'}, inplace=True)
        BULK.set_index('Date',inplace=True)

        target_columns = []
        for c in BULK.columns:
            if c in var_names:
                target_columns.append(c)
        if len(target_columns) == 0:
            print(src, ': No features included')
        else:
            print(f'{src} : {len(target_columns)} features found')

        bulk_slice = BULK.loc[:,target_columns]
        df_imp = pd.merge(df_imp, bulk_slice, left_index = True, right_index = True, how = 'outer')


    if len(df_imp.columns) == len(var_names):
        print('n!!! 모니터링용 중요변수 확보 성공 !!!\n')
    elif len([l for l in var_names if l not in df_imp.columns and l.split('$')[0] != 'BALANCE']) == 0:     # 누락 변수가 모두 BALANCE 인 경우 제외
        print('n!!! 모니터링용 중요변수 확보 성공 !!!\n')    
    else:
        print(f'n!!! 중요변수 {len(var_names)-len(df_imp.columns)}개 누락 - 확인필요 !!!\n')  
        print([col for col in var_names if col not in df_imp.columns])



    # 중요 변수 수집 원천 마지막 수집일 확인
    print(f'==========================================================================')
    print(f'=== 중요 변수 수집 원천 마지막 수집일 확인 ==================================')
    lvi = df_imp.apply(pd.Series.last_valid_index)
    warning_threshold = 30

    if len(df_imp.columns) == 0:
        print(f'n!!! 중요변수 전체 누락 - 확인필요 !!!n')
    for c in df_imp.columns:
        print(c, ' 마지막 수집일 : ', lvi[c])
        # 미수집일수
        missing = (pd.to_datetime(today)- lvi[c]).days
        print('최종 수집일로 부터 ',missing,' 일 경과')
        if missing >= warning_threshold:
            print('*********************경고*********************')
            print(df_imp.loc[lvi[c]-BDay(20):lvi[c],c].dropna())
        else:
            print('통과')
        print('------------------------------------------------------------')
        
    sys.stdout = orig_stdout
    f.close()
    
    return df_imp

