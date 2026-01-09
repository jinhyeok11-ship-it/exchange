# -*- coding: utf-8 -*-
"""
Created on Thu July 7 10:41:21 2022

@author: Junsung Kim
"""

import pandas as pd
import dlp
import sqlite3
from sqlite3 import Error
from pypika import Query, Table
from datetime import date


class DBHelper:
    
    def __init__(self):
        # mldl dataset path 지정
        self.db_path = dlp.dataset_paths['DB']
        self.var_path = dlp.dataset_paths['VAR']
        self.set_path = dlp.dataset_paths['SET']
        self.eda_path = dlp.dataset_paths['EDA']
        # mldl dataset '납사_DB'의 sqlite3 데이터베이스 파일 경로
        self.db_file = dlp.dataset_paths['DB']+"/data/naph.db"
        self.conn = None
        
    def close_connection(self):
        self.conn.close()
        return
    
    def create_connection(self):
        conn = None
        try:
            conn = sqlite3.connect(self.db_file)
            self.conn = conn
            return conn
        except Error as e:
            print(e)
        return conn


# ### 1. Crawling

    # 변수 메타 정보 조회
    def select_from_var(self, **kwargs):
        conn = self.create_connection()
        tb_var = Table('TB_VAR_META')
        query = Query.from_(tb_var).select('*')

        if 'SRC1' in kwargs.keys():
            query = query.where(tb_var.SRC1==kwargs['SRC1'])
        if 'SRC2' in kwargs.keys():
            query = query.where(tb_var.SRC2==kwargs['SRC2'])            
        if 'COUNTRY' in kwargs.keys():
            query = query.where(tb_var.COUNTRY==kwargs['COUNTRY']) 
        if 'KEYWORD' in kwargs.keys():
            query = query.where(tb_var.KEYWORD==kwargs['KEYWORD']) 
        if 'DERIVED' in kwargs.keys():
            query = query.where(tb_var.DERIVED==kwargs['DERIVED'])             
        if 'FREQ' in kwargs.keys():
            query = query.where(tb_var.FREQ==kwargs['FREQ'])             
        if 'CTO' in kwargs.keys():
            query = query.where(tb_var.CTO==kwargs['CTO'])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        
        except Error as e:
            print(e)
            
    def update_var(self, **kwargs):
        conn = self.create_connection()
        tb_var = Table('TB_VAR_META')
        query = tb_var.update()
        if 'ST_DATE' in kwargs.keys():
            query = query.set(tb_var.ST_DATE, kwargs['ST_DATE'])
        if 'END_DATE' in kwargs.keys():
            query = query.set(tb_var.END_DATE, kwargs['END_DATE'])
        if 'UPDATE_DATE' in kwargs.keys():
            query = query.set(tb_var.UPDATE_DATE, kwargs['UPDATE_DATE'])
        
        query = query.where(tb_var.VAR_NAME == kwargs['VAR_NAME'])
        try:
            if conn != None:
                c = conn.cursor()
                c.execute(str(query))
                conn.commit()
                conn.close()
            else:
                print('conn err')
        except Error as e:
            print(e)

# ### 2. 전처리 pipeline


    # 전처리 결과 DataFrame 조회
    #
    def select_from_set_unique(self, **kwargs):
        conn = self.create_connection()
        tb_set = Table('TB_SET_META')
        query = Query.from_(tb_set).select('*')
        # STEP : String - 전처리 단계 ex) OUTL_FULL, SCLD 등 
        if 'STEP' in kwargs.keys():
            query = query.where(tb_set.STEP==kwargs['STEP'])
        # SET_VER : String - 전처리 버전 ex) vYYYY-mm-dd_shift
        if 'SET_VER' in kwargs.keys():
            query = query.where(tb_set.SET_VER==kwargs['SET_VER'])   
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            for i in range(len(race_result)):
                direc = race_result.loc[i]['DIR']
                df = pd.read_pickle(direc)
            return df
        except Error as e:
            print(e) 

    # 전처리 결과 DataFrame 저장 및 TB_SET_META row 추가
    def insert_into_set(self, **kwargs):
        conn = self.create_connection()
        tb_set = Table('TB_SET_META')
        SET_NAME = None
        STEP = None
        SET_VER = None
        DATA_VER = None
        VAR_COUNT = None
        ST_DATE = None
        END_DATE = None
        UPDATE_DATE = None
        DIR = None
        DESC = None
        DF = None

        if 'STEP' in kwargs.keys():
            STEP = kwargs['STEP']
        if 'SET_VER' in kwargs.keys():
            SET_VER = kwargs['SET_VER']
        if 'DATA_VER' in kwargs.keys():
            DATA_VER = kwargs['DATA_VER']
        if 'DESC' in kwargs.keys():
            DESC = kwargs['DESC']
        if 'DF' in kwargs.keys():
            DF = kwargs['DF']
          
        SET_NAME = 'SET_'+STEP+'_v'+str(SET_VER)
        if 'Date' in DF.columns:
            datelist = list(DF['Date'])
            ST_DATE = datelist[0]
            END_DATE = datelist[-1]
        else:
            ST_DATE = DF.index[0]
            END_DATE = DF.index[-1]
        today = date.today()
        UPDATE_DATE = today.isoformat()
        DIR = self.set_path + "/data/v"+SET_VER+"/" + STEP + "/"+SET_NAME+".pkl"
        VAR_COUNT = len(DF.columns) - 1
        
        query = Query.into(tb_set)
        query = query.columns(tb_set.SET_NAME, tb_set.STEP, tb_set.SET_VER, tb_set.DATA_VER, tb_set.VAR_COUNT, tb_set.ST_DATE,tb_set.END_DATE,tb_set.UPDATE_DATE,tb_set.DIR,tb_set.DESC)
        query = query.insert(SET_NAME, STEP, SET_VER, DATA_VER, VAR_COUNT, ST_DATE, END_DATE, UPDATE_DATE, DIR, DESC)
        
        try:
            if conn != None:
                c = conn.cursor()
                c.execute(str(query))
                conn.commit()
                conn.close()
                DF.to_pickle(DIR)
            else:
                print('conn err')
        except Error as e:
            print(e)
        return
    
    def insert_into_eda_rslt(self, **kwargs):
        conn = self.create_connection()
        tb_eda_rslt = Table('TB_EDA_RSLT')

        EDA_NAME = None
        STEP = None
        SET_NAME = None
        SET_VER = None
        DATA_VER = None
        DIR = None
        UPDATE_DATE = None
        DESC = None
        DF = None

        if 'STEP' in kwargs.keys():
            STEP = kwargs['STEP']
        if 'SET_VER' in kwargs.keys():
            SET_VER = kwargs['SET_VER']
        if 'DATA_VER' in kwargs.keys():
            DATA_VER = kwargs['DATA_VER']
        if 'DESC' in kwargs.keys():
            DESC = kwargs['DESC']
        if 'DIR' in kwargs.keys():
            DIR = kwargs['DIR']
        if 'DF' in kwargs.keys():
            DF = kwargs['DF']
        
        SET_NAME = 'SET_'+STEP+'_v'+str(SET_VER)
        EDA_NAME = 'EDA_'+STEP+'_v'+str(SET_VER)
        today = date.today()
        UPDATE_DATE = today.isoformat()
        DIR = self.eda_path +"/data/v"+SET_VER+"/"+STEP+"/"+EDA_NAME+".pkl"
        
        query = Query.into(tb_eda_rslt)
        query = query.columns(tb_eda_rslt.EDA_NAME, tb_eda_rslt.STEP, tb_eda_rslt.SET_NAME,tb_eda_rslt.SET_VER, tb_eda_rslt.DATA_VER, tb_eda_rslt.DIR, tb_eda_rslt.UPDATE_DATE,tb_eda_rslt.DESC)
        query = query.insert(EDA_NAME, STEP, SET_NAME, SET_VER, DATA_VER, DIR, UPDATE_DATE, DESC)
        
        try:
            if conn != None:
                c = conn.cursor()
                c.execute(str(query))
                conn.commit()
                conn.close()
                DF.to_pickle(DIR)
            else:
                print('conn err')
        except Error as e:
            print(e)
            #rollback
            
            
    def select_from_eda_rslt_unique(self, **kwargs):
        conn = self.create_connection()
        tb_set = Table('TB_EDA_RSLT')
        query = Query.from_(tb_set).select('*')
        if 'STEP' in kwargs.keys():
            query = query.where(tb_set.STEP==kwargs['STEP'])
        if 'SET_VER' in kwargs.keys():
            query = query.where(tb_set.SET_VER==kwargs['SET_VER'])   
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            for i in range(len(race_result)):
                direc = race_result.loc[i]['DIR']
                df = pd.read_pickle(direc)
            return df
        except Error as e:
            print(e) 

# ### 3.TARGET

    #TB_TARGET
    def insert_into_target(self, df):
        conn = self.create_connection()
        try:
            df.to_sql('TB_TARGET', conn, index = False, if_exists = 'append')
        except Error as e:
            print(e)
        conn.close()  

    def select_from_target(self, **kwargs):
        conn = self.create_connection()
        tb = Table('TB_TARGET')
        query = Query.from_(tb).select('*')
        
        if 'DATE' in kwargs.keys():
            query = query.where(tb.DATE==kwargs['DATE'])
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = query.where(tb.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e)
            
    def delete_from_target(self, **kwargs):
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_TARGET\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)

# ### 4. CNN

    #TB_SIG_PRED_RSLT
    def insert_into_sig_pred_rslt(self, df):
        conn = self.create_connection()
        try:
            df.to_sql('TB_SIG_PRED_RSLT', conn, index = False, if_exists = 'append')
        except Error as e:
            print(e)        
        conn.close()


    def select_from_sig_pred_rslt(self, **kwargs):
        conn = self.create_connection()
        tb = Table('TB_SIG_PRED_RSLT')
        query = Query.from_(tb).select('*')
        if 'MODEL_ID' in kwargs.keys():
            query = query.where(tb.MODEL_ID==kwargs['MODEL_ID'])
        if 'PRED_DATE_START' in kwargs.keys() and 'PRED_DATE_END' in kwargs.keys():
            query = query.where(tb.PRED_DATE[kwargs['PRED_DATE_START'] : kwargs['PRED_DATE_END']])
        if 'PRED_DATE' in kwargs.keys():
            query = query.where(tb.PRED_DATE==kwargs['PRED_DATE'])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e)
            
            
    def delete_from_type_pred_rslt(self, **kwargs):
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_SIG_PRED_RSLT\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)


# ### 5. TYPE            

    #TB_TYPE_PRED_RSLT
    def insert_into_type_pred_rslt(self, df):
        conn = self.create_connection()
        try:
            df.to_sql('TB_TYPE_PRED_RSLT', conn, index = False, if_exists = 'append')
        except Error as e:
            print(e)
        conn.close()
        
    def select_from_type_pred_rslt(self, **kwargs):
        conn = self.create_connection()
        tb = Table('TB_TYPE_PRED_RSLT')
        query = Query.from_(tb).select('*')
        
        if 'PRED_DATE' in kwargs.keys():
            query = query.where(tb.PRED_DATE==kwargs['PRED_DATE'])
        if 'PRED_DATE_START' in kwargs.keys() and 'PRED_DATE_END' in kwargs.keys():
            query = query.where(tb.PRED_DATE[kwargs['PRED_DATE_START']:kwargs['PRED_DATE_END']])
        
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e)
            
    def delete_from_type_pred_rslt(self, **kwargs):
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_TYPE_PRED_RSLT\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)

    def select_from_type_pred_rank(self, **kwargs):
        conn = self.create_connection()
        tb = Table('TB_TYPE_PRED_RANK')
        query = Query.from_(tb).select('*')

        if 'PRED_DATE' in kwargs.keys():
            query = query.where(tb.PRED_DATE==kwargs['PRED_DATE'])

        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e)

    def insert_into_type_pred_rank(self, df):
        conn = self.create_connection()
        try:
            df.to_sql('TB_TYPE_PRED_RANK', conn, index = False, if_exists = 'append')
        except Error as e:
            print(e)
        conn.close()  

# ### 6. Base


    #TB_BASE_PRED_RSLT
    def insert_into_base_pred_rslt(self, df):
        conn = self.create_connection()
        try:
            df.to_sql('TB_BASE_PRED_RSLT', conn, index = False, if_exists = 'append')
        except Error as e:
            print(e)
        conn.close()
        
    def select_from_base_pred_rslt(self, **kwargs):
        conn = self.create_connection()
        tb = Table('TB_BASE_PRED_RSLT')
        query = Query.from_(tb).select('*')
        if 'MODEL_ID' in kwargs.keys():
            query = query.where(tb.MODEL_ID==kwargs['MODEL_ID'])
        if 'PRED_TARGET_POINT' in kwargs.keys():
            query = query.where(tb.PRED_TARGET_POINT==kwargs['PRED_TARGET_POINT'])
        if 'PRED_TARGET_DATE_START' in kwargs.keys() and 'PRED_TARGET_DATE_END' in kwargs.keys():
            query = query.where(tb.PRED_TARGET_DATE[kwargs['PRED_TARGET_DATE_START'] : kwargs['PRED_TARGET_DATE_END']])
        if 'PRED_DATE' in kwargs.keys():
            query = query.where(tb.PRED_DATE == kwargs['PRED_DATE'])

        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e)

    def delete_from_base_pred_rslt(self, **kwargs):
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_BASE_PRED_RSLT\" WHERE \"UPDATE_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\' AND MODEL_ID LIKE \''+ kwargs['MODEL_ID']+'%\''
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)

            
    #TB_BASE_FEAT_LIST
    def insert_into_base_feat_list(self, df):
        conn = self.create_connection()
        try:
            df.to_sql('TB_BASE_FEAT_LIST', conn, index = False, if_exists = 'append')
        except Error as e:
            print(e)        
        conn.close()

    def select_from_base_feat_list(self, **kwargs):
        conn = self.create_connection()
        tb = Table('TB_BASE_FEAT_LIST')
        query = Query.from_(tb).select('*')
        if 'BASE_PRED_ID' in kwargs.keys():
            query = query.where(tb.BASE_PRED_ID==kwargs['BASE_PRED_ID'])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e)

# #### 8. NEWS

    #TB_NEWS_PRED_RSLT
    def insert_into_news_pred_rslt(self, df):
        conn = self.create_connection()
        try:
            df.to_sql('TB_NEWS_PRED_RSLT', conn, index = False, if_exists = 'append')
        except Error as e:
            print(e)
        conn.close()
    
    def select_from_news_pred_rslt(self, **kwargs):
        conn = self.create_connection()
        tb = Table('TB_NEWS_PRED_RSLT')
        query = Query.from_(tb).select('*')
        if 'NEWS_DATE' in kwargs.keys():
            query = query.where(tb.NEWS_DATE==kwargs['NEWS_DATE'])
        if 'NEWS_DATE_START' in kwargs.keys() and 'NEWS_DATE_END' in kwargs.keys():
            query = query.where(tb.NEWS_DATE[kwargs['NEWS_DATE_START']:kwargs['NEWS_DATE_END']])
        
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e)

            

# ### D. 정확도

    #PRED_ACCR_RSLT
    def select_from_pred_accr(self, **kwargs):
        conn = self.create_connection()
        tb = Table('TB_PRED_ACCR')
        query = Query.from_(tb).select('*')
        if 'MODEL_ID' in kwargs.keys():
            query = query.where(tb.MODEL_ID==(kwargs['MODEL_ID']))
        if 'ACCR_TYPE' in kwargs.keys():
            query = query.where(tb.ACCR_TYPE==(kwargs['ACCR_TYPE']))
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = query.where(tb.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        
        except Error as e:
            print(e)
            
    def insert_into_pred_accr(self, df):
        conn = self.create_connection()
        try:
            df.to_sql('TB_PRED_ACCR', conn, index = False, if_exists = 'append')
        except Error as e:
            print(e)
        conn.close()

    def select_from_ti_meta(self, **kwargs):
        conn = self.create_connection()
        tb_ti_meta = Table('TB_TI_META')
        query = Query.from_(tb_ti_meta).select('*')
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e) 
            
    def select_from_postfix_meta(self, **kwargs):
        conn = self.create_connection()
        tb_postfix_meta = Table('TB_POSTFIX_META')
        query = Query.from_(tb_postfix_meta).select('*')
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        except Error as e:
            print(e) 

