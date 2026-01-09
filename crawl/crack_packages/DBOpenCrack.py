# -*- coding: utf-8 -*-


"""
2022.12.14
EY Consulting
Created: JungJinwook
Modified: JaeYoonChun
"""

import os, sys
import pandas as pd
import numpy as np
import pickle
import functools
import dlp
import sqlite3
from sqlite3 import Error
from pypika import Query, Table, Parameter, functions as fn
from datetime import date
from dateutil.relativedelta import relativedelta
from calendar import monthrange
from pandas.tseries.offsets import BDay
import numpy as np
from datetime import timedelta
import datetime

class DBOpenCrack : 
    ver = 'V2.0.14'
    update_date = '2022-12-14'
    """
    크랙 데이터베이스 DML, DCL을 수행하도록 하는 클래스
    
    직접적인 관리를 목적으로 하지 않으며, 조작을 위한다.
    
    
    :param bool boolean_: 제어 허가 여부(True or False)
    
    예제:
            다음과 같이 사용:
            
            >>> obj = DBOpenCrack.DBOpenCrack(False)
            #select문만 사용가능
            
            >>> obj = DBOpenCrack.DBOpenCrack(True)
            #select, delete, update, insert문 사용가능
    """
    
    def version(self) :
        """
        클래스 버전 확인 메소드
        """
        
        print('DBOpenCrack')
        print('version : ', self.ver)
        print('update date : ',self.update_date)
        return self.ver
    
    def __init__(self, boolean_, view_):
        """
        클래스 생성자
        """
        # mldl dataset path 지정
        ######################define crack_db_path#########################
        self.db_path = dlp.dataset_paths['CRACK_DB']
#         self.var_path = dlp.dataset_paths['CRACK_VAR']
#         self.set_path = dlp.dataset_paths['CRACK_SET']
#         self.data_path = dlp.dataset_paths['BULKDATA']
        self.db_file = dlp.dataset_paths['CRACK_DB']+"/data/crack_new.db"
        #self.db_file = f"./DAILY_BATCH/crack.db"
        ##################################################################
        
        ######################define naph_db_path#########################
        self.naph_db_path = dlp.dataset_paths['DB']
        self.naph_db_file = dlp.dataset_paths['DB']+"/data/naph.db"
        ##################################################################
        # mldl dataset 'crack_DB'의 sqlite3 데이터베이스 파일 경로
        # Return 값 조정
        self.view = view_
        
        #DB 테이블 수정 허용 여부 변수(global)
        self.modification_permit = boolean_
        
        self.conn = None

    def close_connection(self):
        """
        DB 연결 종료 메소드
        
        :returns: 0
        """
        self.conn.close()
        return
    
    def create_connection(self):
        """
        DB 연결 메소드
        
        :returns: sqlite3.connect(DB) result

        """
        conn = None
        try:
            conn = sqlite3.connect(self.db_file)
            self.conn = conn
            return conn
        except Error as e:
            print(e)
        return conn
    
    def create_connection_naph(self):
        """
        DB 연결 메소드
        
        :returns: sqlite3.connect(DB) result

        """
        conn = None
        try:
            conn = sqlite3.connect(self.naph_db_file)
            self.conn = conn
            return conn
        except Error as e:
            print(e)
        return conn
    
    def create_table(self, query):
        '''
        CREATE TABLE 함수
        
        예제:
            다음과 같이 사용:
            
            >>> query = 'CREATE TABLE TB_VAR_META (DATE TEXT NOT NULL, UPDATE_DATE TEXT NOT NULL)'
            >>> obj.create_table(query)
        '''
        if(not self.modification_permit) :
            print("CREATE TABLE not permitted!")
            return
        
        conn = self.create_connection()
        try:
            c = conn.cursor()
            print(query)
            c.execute(query)
        except Error as e:
            print(e)
    
    def show_tables(self):
        '''
        SHOW TABLES 함수
        
        예제:
            다음과 같이 사용:
            
            >>> obj.show_tables()
        '''
        conn = self.create_connection()
        query = "SELECT name FROM sqlite_master WHERE type='table';"
        try:
            c = conn.cursor()
            c.execute(query)
            tables = c.fetchall()
            for no, table_name in enumerate(tables):
                no+=1
                table_name = table_name[0]
                print(str(no).zfill(2), table_name)
        except Error as e:
            print(e)
    
    def drop_table(self, table_name):
        '''
        DROP TABLE 함수
        
        예제:
            다음과 같이 사용:
            
            >>> table_name = 'TB_XXXX_XXXX'
            >>> obj.drop_table(table_name)
        '''
        if(not self.modification_permit) :
            print("DROP TABLE not permitted!")
            return
        
        conn = self.create_connection()
        tb_set = Table(table_name)
        query = f'DROP TABLE "{table_name}"'
        try:
            c = conn.cursor()
            print(f'table {table_name} deleted!')
            c.execute(query)
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # VAR_META TABLE
    # 운영용 - 5번
    ################################################################################################################################################
    def select_from_var_meta(self, **kwargs):
        '''
        TB_VAR_META 테이블 조회 메소드
        
        :return: pandas.DataFrame(columns=['VAR_NAME', 'VAR_NAME_SEARCH', 'SRC1', 'SRC2', 'FREQ', 'COUNTRY',
        'KEYWORD', 'THEME', 'STATION', 'POPULARITY', 'DESC', 'USE_KOREX', 'USE_CRACK', 'VAR_SRC', 'VAR_TYPE'])
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_var_meta()
        '''
        conn = self.create_connection()
        tb_set = Table('TB_VAR_META')
        query = Query.from_(tb_set).select('*')
        
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            return race_result
        
        except Error as e:
            print(e)
    
    def insert_into_var_meta(self, df):
        """
        TB_VAR_META 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_var_meta(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_VAR_META', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    
    def delete_from_var_meta(self, **kwargs):
        """
        TB_VAR_META 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_real_brent_signal()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return

        conn = self.create_connection()
        if 'VAR_' in kwargs.keys():
            query = 'DELETE FROM \"TB_VAR_META\" WHERE \"VAR_NAME\" = \'' + kwargs['VAR_'] +'\''
        else:
            query = 'DELETE FROM \"TB_VAR_META\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    ################################################################################################################################################
    # DASHBOARD - 1, 2번
    ################################################################################################################################################
    def select_from_crack_real_val(self, **kwargs) :
        """
        TB_CRACK_REAL_VAL 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'CRACK_PREV_DAY_VAL', 'CRACK_PREV_DAY_CHGVAL', 'CRACK_PREV_DAY_CHGRAT', 'CRACK_HALF_M_MEAN',
       'CRACK_PREV_THREE_YR_MAX_VAL', 'CRACK_PREV_YR_MAX_VAL', 'CRACK_PREV_SIX_M_MAX_VAL',
       'CRACK_PREV_THREE_YR_MIN_VAL', 'CRACK_PREV_YR_MIN_VAL', 'CRACK_PREV_SIX_M_MIN_VAL', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_real_val()
            >>> result = obj.select_from_crack_real_val(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_real_val(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_REAL_VAL')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'UPDATE_DATE']).drop_duplicates(['DATE'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_crack_real_val(self, df):
        """
        TB_CRACK_REAL_VAL 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_crack_real_val(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_REAL_VAL', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_crack_real_val(self, **kwargs):
        """
        TB_CRACK_REAL_VAL 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_crack_real_val()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_REAL_VAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_REAL_VAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_REAL_VAL\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_crack_real_val(self, df, **kwargs):
        """
        TB_CRACK_REAL_VAL 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_crack_real_val(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_REAL_VAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_CRACK_REAL_VAL', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 3, 4번 - 1
    ################################################################################################################################################
    def select_from_crack_pred_val(self, **kwargs) :
        """
        TB_CRACK_PRED_VAL 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['PRED_DATE', 'MDL_NM', 'TARGET_HALF_M',
        'MDL_ADJ_CHGVAL', 'MDL_ADJ_CHGRAT', 'MDL_ADJ_VAL_BOT', 'MDL_ADJ_VAL_TOP', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_pred_val()
            >>> result = obj.select_from_crack_pred_val(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_pred_val(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_PRED_VAL')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['PRED_DATE', 'MDL_NM', 'TARGET_HALF_M', 'UPDATE_DATE']).drop_duplicates(['PRED_DATE', 'MDL_NM', 'TARGET_HALF_M'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_crack_pred_val(self, df):
        """
        TB_CRACK_PRED_VAL 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_crack_pred_val(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_PRED_VAL', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_crack_pred_val(self, **kwargs):
        """
        TB_CRACK_PRED_VAL 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_crack_pred_val()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_VAL\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_VAL\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_PRED_VAL\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_crack_pred_val(self, df, **kwargs):
        """
        TB_CRACK_PRED_VAL 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_crack_pred_val(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_VAL\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_CRACK_PRED_VAL', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 3, 4번 - 2
    ################################################################################################################################################
    def select_from_crack_pred_ens_half_m(self, **kwargs) :
        """
        TB_CRACK_PRED_ENS_HALF_M 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['PRED_DATE', 'TARGET_HALF_M', 'INF_ORG_VAL', 'DAR_ORG_VAL', 'INF_ADJ_VAL', 'DAR_ADJ_VAL', 'ENS_ADJ_VAL', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_pred_ens_half_m()
            >>> result = obj.select_from_crack_pred_ens_half_m(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_pred_ens_half_m(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_PRED_ENS_HALF_M')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['PRED_DATE', 'TARGET_HALF_M', 'UPDATE_DATE']).drop_duplicates(['PRED_DATE', 'TARGET_HALF_M'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_crack_pred_ens_half_m(self, df):
        """
        TB_CRACK_PRED_ENS_HALF_M 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_crack_pred_ens_half_m(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_PRED_ENS_HALF_M', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_crack_pred_ens_half_m(self, **kwargs):
        """
        TB_CRACK_PRED_ENS_HALF_M 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_crack_pred_ens_half_m()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_ENS_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_ENS_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_PRED_ENS_HALF_M\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_crack_pred_ens_half_m(self, df, **kwargs):
        """
        TB_CRACK_PRED_ENS_HALF_M 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_crack_pred_ens_half_m(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_ENS_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_CRACK_PRED_ENS_HALF_M', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 5번 - 1
    ################################################################################################################################################
    def select_from_crack_trend_ens_detail(self, **kwargs) :
        """
        TB_CRACK_TREND_ENS_DETAIL 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'PRED_DATE', 'TARGET_HALF_M', 'ENS_ADJ_VAL', 'RANGE', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_trend_ens_detail()
            >>> result = obj.select_from_crack_trend_ens_detail(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_trend_ens_detail(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_TREND_ENS_DETAIL')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'PRED_DATE', 'TARGET_HALF_M', 'UPDATE_DATE']).drop_duplicates(['DATE', 'PRED_DATE', 'TARGET_HALF_M', 'RANGE'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_crack_trend_ens_detail(self, df):
        """
        TB_CRACK_TREND_ENS_DETAIL 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_crack_trend_ens_detail(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_TREND_ENS_DETAIL', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_crack_trend_ens_detail(self, **kwargs):
        """
        TB_CRACK_TREND_ENS_DETAIL 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_crack_trend_ens_detail()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_TREND_ENS_DETAIL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_TREND_ENS_DETAIL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_TREND_ENS_DETAIL\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_crack_trend_ens_detail(self, df, **kwargs):
        """
        TB_CRACK_TREND_ENS_DETAIL 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_crack_trend_ens_detail(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_TREND_ENS_DETAIL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_CRACK_TREND_ENS_DETAIL', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 5번 - 2
    ################################################################################################################################################
    def select_from_real_crack_signal(self, **kwargs) :
        """
        TB_REAL_CRACK_SIGNAL 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'CRACK_VAL', 'MA_3_VAL', 'MA_5_VAL', 'MACD_VAL', 'SIGNAL_VAL', 'DIFF_VAL',
        'CVR_P_MACD_VAL', 'BOUND_5P_VAL', 'BOUND_95P_VAL', 'MT_3_VAL', 'MT_5_VAL', 'SUM_MT_VAL', 'CVR_P_MT_VAL', 'CHANGE_VAL',
        'GAIN_VAL', 'LOSS_VAL', 'AVG_GAIN_VAL', 'AVG_LOSS_VAL', 'RS_VAL', 'RSI_VAL', 'CVR_P_RSI_VAL', 'CVR_P_VAL', 'CVR_P_VAL_DIREC', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_real_crack_signal()
            >>> result = obj.select_from_real_crack_signal(DATE = '2020-01-01')
            >>> result = obj.select_from_real_crack_signal(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_REAL_CRACK_SIGNAL')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'UPDATE_DATE']).drop_duplicates(['DATE'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_real_crack_signal(self, df):
        """
        TB_REAL_CRACK_SIGNAL 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_real_crack_signal(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_REAL_CRACK_SIGNAL', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_real_crack_signal(self, **kwargs):
        """
        TB_REAL_CRACK_SIGNAL 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_real_crack_signal()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_SIGNAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_SIGNAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_REAL_CRACK_SIGNAL\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_real_crack_signal(self, df, **kwargs):
        """
        TB_REAL_CRACK_SIGNAL 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_real_crack_signal(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_SIGNAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_REAL_CRACK_SIGNAL', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 6번
    ################################################################################################################################################
    def select_from_crack_pred_accr(self, **kwargs) :
        """
        TB_CRACK_PRED_ACCR 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'MDL_NM', 'ACCR_TYPE', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 'VALUE', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_pred_accr()
            >>> result = obj.select_from_crack_pred_accr(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_pred_accr(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_PRED_ACCR')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'MDL_NM', 'ACCR_TYPE', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 'UPDATE_DATE']).drop_duplicates(['DATE', 'MDL_NM', 'ACCR_TYPE', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_crack_pred_accr(self, df):
        """
        TB_CRACK_PRED_ACCR 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_crack_pred_accr(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_PRED_ACCR', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_crack_pred_accr(self, **kwargs):
        """
        TB_CRACK_PRED_ACCR 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_crack_pred_accr()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_ACCR\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_ACCR\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_PRED_ACCR\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_crack_pred_accr(self, df, **kwargs):
        """
        TB_CRACK_PRED_ACCR 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_crack_pred_accr(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_ACCR\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_CRACK_PRED_ACCR', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 7번
    ################################################################################################################################################
    def select_from_past_trend(self, **kwargs) :
        """
        TB_PAST_TREND 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['HALF_M', 'BRENT_VAL', 'BRENT_CHGRAT', 'MOPJ_VAL', 'MOPJ_CHGRAT', 'CRACK_VAL', UPDATE_DATE])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_past_trend()
            >>> result = obj.select_from_past_trend(HALF_M_START = '2020-01_1H', HALF_M_END = '2020-03_2H')
        """
        conn = self.create_connection()
        tb_set = Table('TB_PAST_TREND')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'HALF_M_START' in kwargs.keys() and 'HALF_M_END' in kwargs.keys():
                query = query.where(tb_set.HALF_M[kwargs['HALF_M_START']:kwargs['HALF_M_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['HALF_M', 'UPDATE_DATE']).drop_duplicates(['HALF_M'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_past_trend(self, df):
        """
        TB_PAST_TREND 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_past_trend(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_PAST_TREND', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_past_trend(self, **kwargs):
        """
        TB_PAST_TREND 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_past_trend()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'HALF_M_START' in kwargs.keys() and 'HALF_M_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_PAST_TREND\" WHERE \"HALF_M\" BETWEEN \''+kwargs['HALF_M_START']+'\' AND \''+kwargs['HALF_M_END']+'\''
        else:
            query = 'DELETE FROM \"TB_PAST_TREND\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_past_trend(self, df, **kwargs):
        """
        TB_PAST_TREND 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_past_trend(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'HALF_M_START' in kwargs.keys() and 'HALF_M_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_PAST_TREND\" WHERE \"HALF_M\" BETWEEN \''+kwargs['HALF_M_START']+'\' AND \''+kwargs['HALF_M_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_PAST_TREND', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['HALF_M_START']} to {kwargs['HALF_M_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 8번 - 1
    ################################################################################################################################################
    def select_from_brent_pred_half_m(self, **kwargs) :
        """
        TB_BRENT_PRED_HALF_M 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M', 'BRENT_ORG_VAL', 'BRENT_ADJ_VAL', 'BRENT_DIREC', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_brent_pred_half_m()
            >>> result = obj.select_from_brent_pred_half_m(DATE = '2020-01-01')
            >>> result = obj.select_from_brent_pred_half_m(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_BRENT_PRED_HALF_M')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M', 'UPDATE_DATE']).drop_duplicates(['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_brent_pred_half_m(self, df):
        """
        TB_BRENT_PRED_HALF_M 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_brent_pred_half_m(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_BRENT_PRED_HALF_M', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_brent_pred_half_m(self, **kwargs):
        """
        TB_BRENT_PRED_HALF_M 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_brent_pred_half_m()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_BRENT_PRED_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_BRENT_PRED_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_BRENT_PRED_HALF_M\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_brent_pred_half_m(self, df, **kwargs):
        """
        TB_BRENT_PRED_HALF_M 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_brent_pred_half_m(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_BRENT_PRED_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_BRENT_PRED_HALF_M', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 8번 - 2
    ################################################################################################################################################
    def select_from_mopj_pred_half_m(self, **kwargs) :
        """
        TB_MOPJ_PRED_HALF_M 테이블 조회 메소드
        
        
        # :return: pandas.DataFrame(columns=['PRED_DATE', 'TARGET_HALF_M', 'MOPJ_PRED_VAL', 'MOPJ_CHGRAT', 'MOPJ_DIREC', 'UPDATE_DATE'])
        :return: pandas.DataFrame(columns=['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M', 'MOPJ_PRED_VAL', 'MOPJ_DIREC', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_mopj_pred_half_m()
            >>> result = obj.select_from_mopj_pred_half_m(DATE = '2020-01-01')
            >>> result = obj.select_from_mopj_pred_half_m(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_MOPJ_PRED_HALF_M')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M', 'UPDATE_DATE']).drop_duplicates(['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_mopj_pred_half_m(self, df):
        """
        TB_MOPJ_PRED_HALF_M 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_mopj_pred_half_m(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_MOPJ_PRED_HALF_M', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_mopj_pred_half_m(self, **kwargs):
        """
        TB_MOPJ_PRED_HALF_M 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_mopj_pred_half_m()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_MOPJ_PRED_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_MOPJ_PRED_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_MOPJ_PRED_HALF_M\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_mopj_pred_half_m(self, df, **kwargs):
        """
        TB_MOPJ_PRED_HALF_M 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_mopj_pred_half_m(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_MOPJ_PRED_HALF_M\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_MOPJ_PRED_HALF_M', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 9번 - 1
    ################################################################################################################################################
    def select_from_crack_index_influence_rank(self, **kwargs) :
        """
        TB_CRACK_INDEX_INFLUENCE_RANK 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', 'VAR_SRC', 'VAR_TYPE', 'VAR_NAME',
        'SRC1', 'SRC2', 'DESC', 'RANK', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_index_influence_rank()
            >>> result = obj.select_from_crack_index_influence_rank(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_index_influence_rank(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
            >>> result = obj.select_from_crack_index_influence_rank(PRED_TARGET_POINT = 'M+1')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_INDEX_INFLUENCE_RANK')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
            if 'PRED_TARGET_POINT' in kwargs.keys():
                query = query.where(tb_set.PRED_TARGET_POINT==kwargs['PRED_TARGET_POINT'])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'PRED_TARGET_POINT', 'RANK', 'UPDATE_DATE']).drop_duplicates(['DATE', 'PRED_TARGET_POINT', 'RANK'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_crack_index_influence_rank(self, df):
        """
        TB_CRACK_INDEX_INFLUENCE_RANK 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_crack_index_influence_rank(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_INDEX_INFLUENCE_RANK', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_crack_index_influence_rank(self, **kwargs):
        """
        TB_CRACK_INDEX_INFLUENCE_RANK 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_crack_index_influence_rank()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_INDEX_INFLUENCE_RANK\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_INDEX_INFLUENCE_RANK\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_INDEX_INFLUENCE_RANK\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_crack_index_influence_rank(self, df, **kwargs):
        """
        TB_CRACK_INDEX_INFLUENCE_RANK 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_crack_index_influence_rank(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_INDEX_INFLUENCE_RANK\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_CRACK_INDEX_INFLUENCE_RANK', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 9번 - 2
    ################################################################################################################################################
    def select_from_crack_index_influence_pie(self, **kwargs) :
        """
        TB_CRACK_INDEX_INFLUENCE_PIE 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', 'VAR_SRC', 'VAR_TYPE', 'VAR_NAME',
        'SRC1', 'SRC2', 'DESC', 'RATIO', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_index_influence_pie()
            >>> result = obj.select_from_crack_index_influence_pie(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_index_influence_pie(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
            >>> result = obj.select_from_crack_index_influence_pie(PRED_TARGET_POINT = 'M+1')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_INDEX_INFLUENCE_PIE')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
            if 'PRED_TARGET_POINT' in kwargs.keys():
                query = query.where(tb_set.PRED_TARGET_POINT==kwargs['PRED_TARGET_POINT'])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                # 대시보드 BLOCK 코드(대시보드팀)에서 max date 바라봄
                return race_result#.sort_values(by=['UPDATE_DATE', 'DATE', 'PRED_TARGET_POINT']).drop_duplicates(['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', 'VAR_SRC', 'VAR_TYPE', 'VAR_NAME', 'SRC1', 'SRC2', 'DESC'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_crack_index_influence_pie(self, df):
        """
        TB_CRACK_INDEX_INFLUENCE_PIE 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_crack_index_influence_pie(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_INDEX_INFLUENCE_PIE', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_crack_index_influence_pie(self, **kwargs):
        """
        TB_CRACK_INDEX_INFLUENCE_PIE 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_crack_index_influence_pie()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_INDEX_INFLUENCE_PIE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_INDEX_INFLUENCE_PIE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_INDEX_INFLUENCE_PIE\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_crack_index_influence_pie(self, df, **kwargs):
        """
        TB_CRACK_INDEX_INFLUENCE_PIE 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_crack_index_influence_pie(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_INDEX_INFLUENCE_PIE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_CRACK_INDEX_INFLUENCE_PIE', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 10번 - 1
    ################################################################################################################################################
    def select_from_real_crack_europe(self, **kwargs) :
        """
        TB_REAL_CRACK_EUROPE 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'TARGET_M', 'CRACK_VAL', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_real_crack_europe()
            >>> result = obj.select_from_real_crack_europe(DATE = '2020-01-01')
            >>> result = obj.select_from_real_crack_europe(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
            >>> result = obj.select_from_real_crack_europe(PRED_TARGET_POINT = 'M+1')
        """
        conn = self.create_connection()
        tb_set = Table('TB_REAL_CRACK_EUROPE')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
            if 'PRED_TARGET_POINT' in kwargs.keys():
                query = query.where(tb_set.PRED_TARGET_POINT==kwargs['PRED_TARGET_POINT'])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'TARGET_M', 'UPDATE_DATE']).drop_duplicates(['DATE', 'TARGET_M'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_real_crack_europe(self, df):
        """
        TB_REAL_CRACK_EUROPE 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_real_crack_europe(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_REAL_CRACK_EUROPE', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_real_crack_europe(self, **kwargs):
        """
        TB_REAL_CRACK_EUROPE 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_real_crack_europe()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_EUROPE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_EUROPE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_REAL_CRACK_EUROPE\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_real_crack_europe(self, df, **kwargs):
        """
        TB_REAL_CRACK_EUROPE 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_real_crack_europe(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_EUROPE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_REAL_CRACK_EUROPE', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # DASHBOARD - 10번 - 2
    ################################################################################################################################################
    def select_from_real_crack_asia(self, **kwargs) :
        """
        TB_REAL_CRACK_ASIA 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'TARGET_M', 'CRACK_VAL', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_real_crack_asia()
            >>> result = obj.select_from_real_crack_asia(DATE = '2020-01-01')
            >>> result = obj.select_from_real_crack_asia(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
            >>> result = obj.select_from_real_crack_asia(PRED_TARGET_POINT = 'M+1')
        """
        conn = self.create_connection()
        tb_set = Table('TB_REAL_CRACK_ASIA')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
            if 'PRED_TARGET_POINT' in kwargs.keys():
                query = query.where(tb_set.PRED_TARGET_POINT==kwargs['PRED_TARGET_POINT'])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'TARGET_M', 'UPDATE_DATE']).drop_duplicates(['DATE', 'TARGET_M'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_real_crack_asia(self, df):
        """
        TB_REAL_CRACK_ASIA 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_real_crack_asia(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_REAL_CRACK_ASIA', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_real_crack_asia(self, **kwargs):
        """
        TB_REAL_CRACK_ASIA 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_real_crack_asia()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_ASIA\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_ASIA\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_REAL_CRACK_ASIA\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_real_crack_asia(self, df, **kwargs):
        """
        TB_REAL_CRACK_ASIA 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_real_crack_asia(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_CRACK_ASIA\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_REAL_CRACK_ASIA', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
        
    ################################################################################################################################################
    # 운영용 - 1번
    ################################################################################################################################################
    def select_from_target_crack(self, **kwargs) :
        """
        TB_TARGET_CRACK 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'CRACK_VAL',
        'CRACK_CHGRAT10', 'CRACK_CHGRAT20', 'CRACK_CHGRAT30', 'CRACK_CHGRAT40', 'CRACK_CHGRAT50', 'CRACK_CHGRAT60', 'CRACK_CHGRAT70',
        'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_target_crack()
            >>> result = obj.select_from_target_crack(DATE = '2020-01-01')
            >>> result = obj.select_from_target_crack(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_TARGET_CRACK')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'UPDATE_DATE']).drop_duplicates(['DATE'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_target_crack(self, df):
        """
        TB_TARGET_CRACK 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_target_crack(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_TARGET_CRACK', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_target_crack(self, **kwargs):
        """
        TB_TARGET_CRACK 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_target_crack()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_TARGET_CRACK\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_TARGET_CRACK\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_TARGET_CRACK\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_target_crack(self, df, **kwargs):
        """
        TB_TARGET_CRACK 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_target_crack(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_TARGET_CRACK\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_TARGET_CRACK', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # 운영용 - 2번
    ################################################################################################################################################
    def select_from_crack_pred_daily(self, **kwargs) :
        """
        TB_CRACK_PRED_DAILY 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD',
        'TARGET_DATE', 'TARGET_HALF_M', 'PRED_VAL', 'CRACK_VAL', 'PRED_TARGET_POINT', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_pred_daily()
            >>> result = obj.select_from_crack_pred_daily(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_pred_daily(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_PRED_DAILY')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                
                col_output = ['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD',
                              'TARGET_DATE', 'TARGET_HALF_M', 'PRED_VAL', 'CRACK_VAL', 'PRED_TARGET_POINT', 'UPDATE_DATE']
                
                # col_g = ['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD', 'TARGET_DATE', 'TARGET_HALF_M', 'PRED_TARGET_POINT']
                # max_date = race_result.groupby(col_g, as_index=False).UPDATE_DATE.max()
                # race_result = pd.merge(race_result, max_date, on=col_g+['UPDATE_DATE'], how='inner')
                
                race_result_g = race_result.groupby(['PRED_DATE', 'MDL_NM', 'TARGET_DATE', 'PRED_TARGET_POINT'], as_index=False).UPDATE_DATE.max()
                race_result_g = pd.merge(race_result_g, race_result, on=race_result_g.columns.tolist(), how='left')                
                return race_result_g[col_output]
        
        except Error as e:
            print(e)
    
    def insert_into_crack_pred_daily(self, df):
        """
        TB_CRACK_PRED_DAILY 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_crack_pred_daily(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_PRED_DAILY', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_crack_pred_daily(self, **kwargs):
        """
        TB_CRACK_PRED_DAILY 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_crack_pred_daily()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_DAILY\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_DAILY\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_PRED_DAILY\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_crack_pred_daily(self, df, **kwargs):
        """
        TB_CRACK_PRED_DAILY 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_crack_pred_daily(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_PRED_DAILY\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_CRACK_PRED_DAILY', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # 운영용 - 3번
    ################################################################################################################################################
    def select_from_target_brent(self, **kwargs) :
        """
        TB_TARGET_BRENT 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'BRENT_VAL', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_target_brent()
            >>> result = obj.select_from_target_brent(DATE = '2020-01-01')
            >>> result = obj.select_from_target_brent(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_TARGET_BRENT')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'UPDATE_DATE']).drop_duplicates(['DATE'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_target_brent(self, df):
        """
        TB_TARGET_BRENT 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_target_brent(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_TARGET_BRENT', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_target_brent(self, **kwargs):
        """
        TB_TARGET_BRENT 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_target_brent()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_TARGET_BRENT\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_TARGET_BRENT\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_TARGET_BRENT\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_target_brent(self, df, **kwargs):
        """
        TB_TARGET_BRENT 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_target_brent(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_TARGET_BRENT\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_TARGET_BRENT', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # 운영용 - 4번
    ################################################################################################################################################
    def select_from_brent_pred_daily(self, **kwargs) :
        """
        TB_BRENT_PRED_DAILY 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['PRED_DATE', 'PRED_HALF_M', 'TARGET_DATE', 'TARGET_HALF_M', 'TARGET_PERIOD', 'BRENT_VAL', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_brent_pred_daily()
            >>> result = obj.select_from_brent_pred_daily(DATE = '2020-01-01')
            >>> result = obj.select_from_brent_pred_daily(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_BRENT_PRED_DAILY')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['PRED_DATE', 'PRED_HALF_M', 'TARGET_DATE', 'TARGET_HALF_M', 'TARGET_PERIOD', 'UPDATE_DATE']).drop_duplicates(['PRED_DATE', 'PRED_HALF_M', 'TARGET_DATE', 'TARGET_HALF_M', 'TARGET_PERIOD'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_brent_pred_daily(self, df):
        """
        TB_BRENT_PRED_DAILY 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_brent_pred_daily(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_BRENT_PRED_DAILY', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_brent_pred_daily(self, **kwargs):
        """
        TB_BRENT_PRED_DAILY 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_brent_pred_daily()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_BRENT_PRED_DAILY\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_BRENT_PRED_DAILY\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_BRENT_PRED_DAILY\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_brent_pred_daily(self, df, **kwargs):
        """
        TB_BRENT_PRED_DAILY 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_brent_pred_daily(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_BRENT_PRED_DAILY\" WHERE \"PRED_DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_BRENT_PRED_DAILY', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)
    
    ################################################################################################################################################
    # 운영용 - 6번
    ################################################################################################################################################
    def select_from_real_brent_signal(self, **kwargs) :
        """
        TB_REAL_BRENT_SIGNAL 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE', 'HALF_M', 'BRENT_VAL', 'CUMM_CHGRAT', 'SIGNAL', 'UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_real_brent_signal()
            >>> result = obj.select_from_real_brent_signal(DATE = '2020-01-01')
            >>> result = obj.select_from_real_brent_signal(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_REAL_BRENT_SIGNAL')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                return race_result.sort_values(by=['DATE', 'HALF_M', 'UPDATE_DATE']).drop_duplicates(['DATE','HALF_M'], keep='last', ignore_index=True)
        
        except Error as e:
            print(e)
    
    def insert_into_real_brent_signal(self, df):
        """
        TB_REAL_BRENT_SIGNAL 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_real_brent_signal(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_REAL_BRENT_SIGNAL', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
        conn.close()
    
    def delete_from_real_brent_signal(self, **kwargs):
        """
        TB_REAL_BRENT_SIGNAL 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_real_brent_signal()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_BRENT_SIGNAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_BRENT_SIGNAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_REAL_BRENT_SIGNAL\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
    
    def update_real_brent_signal(self, df, **kwargs):
        """
        TB_REAL_BRENT_SIGNAL 테이블 갱신 메소드
        모든 데이터 삭제 트랜잭션 수행 후, 데이터 프레임을 한번에 넣는다.
        갱신하고자 하는 데이터프레임은 DB의 Form과 동일하여야 한다.


        :param pandas.DataFrame df : 외부 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.update_real_brent_signal(df_)
        """
        if(not self.modification_permit) :
            print("update not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_REAL_BRENT_SIGNAL\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        try:
            c = conn.cursor()
            c.execute(str(query))
            conn.commit()
            df.to_sql('TB_REAL_BRENT_SIGNAL', conn, index = False, if_exists = 'append')
            print(f"update table from {kwargs['DATE_START']} to {kwargs['DATE_END']}")
            conn.close()
        except Error as e:
            print(e)

    def select_from_crack_daily_rmse(self, **kwargs) :
        """
        TB_CRACK_DAILY_RMSE 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE','MDL_NM','PRED_TARGET_POINT','PRED_DATE','TARGET_DATE_FROM','TARGET_DATE_TO','RMSE','UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_daily_rmse()
            >>> result = obj.select_from_crack_daily_rmse(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_daily_rmse(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_DAILY_RMSE')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                
                col_output = ['DATE','MDL_NM','PRED_TARGET_POINT','PRED_DATE','TARGET_DATE_FROM','TARGET_DATE_TO','RMSE','UPDATE_DATE']

                
                race_result_g = race_result.groupby(['DATE','MDL_NM','PRED_TARGET_POINT','PRED_DATE','TARGET_DATE_FROM','TARGET_DATE_TO','UPDATE_DATE'], as_index=False).UPDATE_DATE.max()
                race_result_g.UPDATE_DATE = race_result_g.UPDATE_DATE.astype(str)
                race_result_g = pd.merge(race_result_g, race_result, on=race_result_g.columns.tolist(), how='left')                
                return race_result_g[col_output]
        
        except Error as e:
            print(e)

    def insert_into_crack_daily_rmse(self, df):
        """
        TB_CRACK_DAILY_RMSE 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_real_brent_signal(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_DAILY_RMSE', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
    def delete_from_crack_daily_rmse(self, **kwargs):
        """
        TB_CRACK_DAILY_RMSE 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_real_brent_signal()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_DAILY_RMSE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_DAILY_RMSE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_DAILY_RMSE\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)

            
            
    def select_from_crack_half_m_rmse(self, **kwargs) :
        """
        TB_CRACK_DAILY_RMSE 테이블 조회 메소드
        
        
        :return: pandas.DataFrame(columns=['DATE','MDL_NM','PRED_TARGET_POINT','PRED_DATE','TARGET_DATE_FROM','TARGET_DATE_TO','RMSE','UPDATE_DATE'])
        
        
        예제:
            다음과 같이 사용:
            
            >>> result = obj.select_from_crack_daily_rmse()
            >>> result = obj.select_from_crack_daily_rmse(DATE = '2020-01-01')
            >>> result = obj.select_from_crack_daily_rmse(DATE_START = '2020-01-01', DATE_END = '2020-02-03')
        """
        conn = self.create_connection()
        tb_set = Table('TB_CRACK_HALF_M_RMSE')
        query = Query.from_(tb_set).select('*')
        
        if(len(kwargs.keys()) != 0) :
            if 'DATE' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE==kwargs['DATE'])
            if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
                query = query.where(tb_set.PRED_DATE[kwargs['DATE_START']:kwargs['DATE_END']])
        try:
            c = conn.cursor()
            result = c.execute(str(query))
            cols = [column[0] for column in result.description]
            race_result = pd.DataFrame.from_records(data=result.fetchall(), columns=cols)
            conn.close()
            if self.view == 'WHOLE':
                return race_result
            elif self.view == 'RECENT':
                
                col_output = ['DATE','MDL_NM','PRED_DATE','TARGET_HALF_M_FROM','TARGET_HALF_M_TO','RMSE','UPDATE_DATE']

                
                race_result_g = race_result.groupby(['DATE','MDL_NM','PRED_DATE','TARGET_HALF_M_FROM','TARGET_HALF_M_TO','UPDATE_DATE'], as_index=False).UPDATE_DATE.max()
                race_result_g.UPDATE_DATE = race_result_g.UPDATE_DATE.astype(str)
                race_result_g = pd.merge(race_result_g, race_result, on=race_result_g.columns.tolist(), how='left')                
                return race_result_g[col_output]
        
        except Error as e:
            print(e)        
            
            
    
    def insert_into_crack_half_m_rmse(self, df):
        """
        TB_CRACK_DAILY_RMSE 테이블 삽입
        DB마지막 인덱스를 시작으로 해서 데이터프레임을 통채로 삽입하는 트랜잭션을 실행한다.
        삽입하고자 하는 데이터프레임은 테이블 스키마와 동일하여야 한다.
        
                
        :param pandas.DataFrame df : 데이터 프레임
        :return: 비정상 종료
        
        
        예제:
            다음과 같이 사용:
            
            >>> obj.insert_into_real_brent_signal(df_)
        """
        if(not self.modification_permit) :
            print("insert not permitted!")
            return
        
        conn = self.create_connection()
        try:
            print('data inserted!')
            df.to_sql('TB_CRACK_HALF_M_RMSE', conn, index = False, if_exists = 'append')
        except Error as e:
            print('insert error')
            print(e)
            
    def delete_from_crack_half_m_rmse(self, **kwargs):
        """
        TB_CRACK_DAILY_RMSE 테이블 삭제 메소드
        
        
        1. Key Arugument 할당 조건에는 해당 row에 대하여 삭제한다.
        2. 모든 row에 대하여 삭제한다.(default)
        
        
        :param keyword argument kwargs: keyword=특정값
        :return: 비정상 종료
        
        예제:
            다음과 같이 사용:
            
            >>> obj.delete_from_real_brent_signal()
        """
        if(not self.modification_permit) :
            print("delete not permitted!")
            return
        
        conn = self.create_connection()
        if 'DATE_START' in kwargs.keys() and 'DATE_END' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_HALF_M_RMSE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE_START']+'\' AND \''+kwargs['DATE_END']+'\''
        elif 'DATE' in kwargs.keys():
            query = 'DELETE FROM \"TB_CRACK_HALF_M_RMSE\" WHERE \"DATE\" BETWEEN \''+kwargs['DATE']+'\' AND \''+kwargs['DATE']+'\''
        else:
            query = 'DELETE FROM \"TB_CRACK_HALF_M_RMSE\"'
        try:
            print(query)
            c = conn.cursor()
            result = c.execute(str(query))
            conn.commit()
            conn.close()
            return result
        except Error as e:
            print(e)
########################################################################################################################
# usage: 과거 실제 반월물 평균값 - TABLE 적재하기 않고 함수로 불러오기
# #######################################################################################################################
def past_trend_x_axis(date=None, n=0):
    import pandas as pd

    lst_dates = pd.date_range(start='2015-01-01', end=date).strftime('%F').tolist()
    lst_dates = list(set([l[:-3]+'_1H' if int(l[-2:]) <= 15 else l[:-3]+'_2H' for l in lst_dates]))
    lst_dates.sort()

    half_m_start = lst_dates[-n]
    half_m_end = lst_dates[-1]

    return half_m_start, half_m_end


########################################################################################################################
# usage: 10번 데이터 (아시아/유럽) 선물가격 - 현업이 upload 안 하는 경우, 가장 최신 데이터 불러오기
# #######################################################################################################################
def get_recent_crack_europe_asia(date):
    '''
    10번 데이터 (아시아/유럽) 선물가격 - 현업이 upload 안 하는 경우
    
    사용방법:
    from DBOpenCrack import get_recent_crack_europe_asia
    europe, asia = get_recent_crack_europe_asia(date='2022-10-13')
    '''
    import DBOpenCrack
    dbo = DBOpenCrack.DBOpenCrack(False)
    europe = dbo.select_from_real_crack_europe()
    asia = dbo.select_from_real_crack_asia()

    recent_date_europe = [x for x in sorted(europe.DATE.unique().tolist()) if x <= date][-1]
    recent_date_asia = [x for x in sorted(asia.DATE.unique().tolist()) if x <= date][-1]

    return europe[europe.DATE == recent_date_europe].reset_index(drop=True), asia[asia.DATE == recent_date_asia].reset_index(drop=True)







